/** WAL-safe agy conversation checkpoints and copy-on-rewind forks synced with agy's Branch format. */
import { Database } from "bun:sqlite";
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync } from "node:fs";
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { isEnoent, isRecord, openSqliteReader } from "@oh-my-pi/pi-utils";
import type { AntigravityCliCheckpoint } from "../../types";
import type { Ledger, LedgerEntry } from "./reconcile";

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const DIGEST = /^[0-9a-f]{64}$/;
const FINGERPRINT_PREFIX = "v2:";
// CortexTrajectoryReferenceType.FORK = 2 in agy's cortex_pb.
const REFERENCE_TYPE_FORK = 2;
/** A conversation untouched this long is deleted; resuming its session falls back to a replay. */
const CONVERSATION_TTL_MS = 14 * 24 * 60 * 60 * 1000;
const SWEEP_INTERVAL_MS = 24 * 60 * 60 * 1000;
let sweepEnabled = true;

interface TrajectoryMetaRow {
	cascade_id: string;
	trajectory_id: string;
	trajectory_type: number;
}

/** Turn the daily sweep of idle conversations on or off for this process; hosts call it from their settings. */
export function configureAgyConversationSweep(enabled: boolean): void {
	sweepEnabled = enabled;
}

/** Store path of a validated ACP conversation UUID; never accepts path components. */
export function conversationStorePath(geminiDir: string, id: string): string {
	if (!UUID.test(id)) throw new Error("Invalid Antigravity CLI conversation id");
	return path.join(geminiDir, "antigravity-cli", "conversations", `${id}.db`);
}

/** Checkpoint sidecar path stored outside agy's conversations directory. */
function checkpointRecordPath(geminiDir: string, id: string): string {
	if (!UUID.test(id)) throw new Error("Invalid Antigravity CLI conversation id");
	return path.join(geminiDir, "omp-checkpoints", `${id}.jsonl`);
}

/**
 * Delete conversations no store, WAL or ledger write touched within the retention window, across every
 * account directory under the agy root. Runs at most once per interval for all processes sharing the root.
 */
export async function sweepConversations(root: string, now = Date.now()): Promise<void> {
	if (!sweepEnabled) return;
	const marker = path.join(root, "conversations-swept");
	try {
		if (now - (await fs.stat(marker)).mtimeMs < SWEEP_INTERVAL_MS) return;
	} catch (error) {
		if (!isEnoent(error)) throw error;
	}
	await Bun.write(marker, "");
	for (const account of await fs.readdir(root, { withFileTypes: true })) {
		if (!account.isDirectory()) continue;
		const geminiDir = path.join(root, account.name);
		let files: string[];
		try {
			files = await fs.readdir(path.join(geminiDir, "antigravity-cli", "conversations"));
		} catch (error) {
			if (isEnoent(error)) continue;
			throw error;
		}
		for (const file of files) {
			const id = file.endsWith(".db") ? file.slice(0, -3) : undefined;
			if (!id || !UUID.test(id)) continue;
			const store = conversationStorePath(geminiDir, id);
			const touched = await Promise.all(
				["", "-wal", ".ledger"].map(suffix =>
					fs.stat(`${store}${suffix}`).then(
						stat => stat.mtimeMs,
						() => 0,
					),
				),
			);
			if (now - Math.max(...touched) >= CONVERSATION_TTL_MS) await deleteConversation(geminiDir, id);
		}
	}
}

/** Inspection result describing whether a recorded checkpoint can be restored in place or forked. */
export interface ConversationRestoreInfo {
	state: "tip" | "rewind";
	isLatestCheckpoint: boolean;
	ownedBySession: boolean;
}

/** Read and record a nonempty turn-end checkpoint bound to this exact transcript digest. */
export function readConversationCheckpoint(
	geminiDir: string,
	id: string,
	digest: string,
	ownerSessionId?: string,
): AntigravityCliCheckpoint {
	if (!DIGEST.test(digest)) throw new Error("Invalid Antigravity CLI transcript digest");
	const store = conversationStorePath(geminiDir, id);
	const db = openSqliteReader(store);
	let checkpoint: AntigravityCliCheckpoint;
	let fingerprint: string;
	try {
		({ checkpoint, fingerprint } = db.transaction(() => {
			assertIdentity(db, id);
			const marks = highWaterMarks(db);
			assertCheckpoint(marks);
			return { checkpoint: marks, fingerprint: prefixFingerprint(db, marks) };
		})());
	} finally {
		db.close();
	}
	appendCheckpointRecord(geminiDir, id, {
		digest,
		checkpoint,
		fingerprint,
		...(typeof ownerSessionId === "string" && ownerSessionId.length > 0 ? { ownerSessionId } : {}),
	});
	return checkpoint;
}

/**
 * Validate a recorded checkpoint against its source store and report its tip/rewind position,
 * whether any later committed checkpoint exists for the store, and whether `ownerSessionId`
 * matches the session that recorded it.
 */
export function inspectConversationRestore(
	geminiDir: string,
	sourceId: string,
	checkpoint: AntigravityCliCheckpoint,
	digest: string,
	ownerSessionId?: string,
): ConversationRestoreInfo {
	assertCheckpoint(checkpoint);
	const store = conversationStorePath(geminiDir, sourceId);
	const recorded = DIGEST.test(digest)
		? readRecordedCheckpoint(geminiDir, sourceId, store, checkpoint, digest)
		: undefined;
	if (!recorded) {
		throw new Error("Antigravity CLI checkpoint was not recorded for this transcript");
	}
	const { record, isLatestCheckpoint } = recorded;
	const source = openSqliteReader(store);
	let state: "tip" | "rewind";
	try {
		state = source.transaction(() => {
			assertIdentity(source, sourceId);
			const current = highWaterMarks(source);
			if (
				checkpoint.steps > current.steps ||
				checkpoint.generations > current.generations ||
				checkpoint.executions > current.executions
			) {
				throw new Error("Antigravity CLI checkpoint exceeds its conversation store");
			}
			if (prefixFingerprint(source, checkpoint) !== record.fingerprint) {
				throw new Error("Antigravity CLI checkpoint history no longer matches its recorded state");
			}
			return checkpoint.steps === current.steps &&
				checkpoint.generations === current.generations &&
				checkpoint.executions === current.executions
				? "tip"
				: "rewind";
		})();
	} finally {
		source.close();
	}
	const ownedBySession =
		typeof ownerSessionId === "string" && ownerSessionId.length > 0 && record.ownerSessionId === ownerSessionId;
	return { state, isLatestCheckpoint, ownedBySession };
}

/**
 * Validate a recorded checkpoint against its source store and report whether it sits at the
 * conversation's current tip (`"tip"`, eligible for native ACP `session/fork`) or behind it
 * (`"rewind"`, requiring a truncated copy).
 */
export function inspectConversationCheckpoint(
	geminiDir: string,
	sourceId: string,
	checkpoint: AntigravityCliCheckpoint,
	digest: string,
): "tip" | "rewind" {
	return inspectConversationRestore(geminiDir, sourceId, checkpoint, digest).state;
}

/**
 * Truncate trailing uncommitted rows from a conversation store in place back to its latest
 * recorded checkpoint, preserving conversation identity and ancestor references so Gemini's
 * server-side prompt cache stays warm. Refuses to truncate if any later committed checkpoint exists.
 */
export function truncateConversationInPlace(
	geminiDir: string,
	id: string,
	at: { checkpoint: AntigravityCliCheckpoint; digest: string },
): void {
	assertCheckpoint(at.checkpoint);
	const store = conversationStorePath(geminiDir, id);
	const recorded = DIGEST.test(at.digest)
		? readRecordedCheckpoint(geminiDir, id, store, at.checkpoint, at.digest)
		: undefined;
	if (!recorded) {
		throw new Error("Antigravity CLI checkpoint was not recorded for this transcript");
	}
	if (!recorded.isLatestCheckpoint) {
		throw new Error("Antigravity CLI checkpoint has a later committed checkpoint and cannot be truncated in place");
	}
	const { checkpoint } = at;
	const db = new Database(store, { readwrite: true, create: false });
	try {
		db.run("PRAGMA busy_timeout = 3000");
		db.transaction(() => {
			assertIdentity(db, id);
			const current = highWaterMarks(db);
			if (
				checkpoint.steps > current.steps ||
				checkpoint.generations > current.generations ||
				checkpoint.executions > current.executions
			) {
				throw new Error("Antigravity CLI checkpoint exceeds its conversation store");
			}
			if (prefixFingerprint(db, checkpoint) !== recorded.record.fingerprint) {
				throw new Error("Antigravity CLI checkpoint history no longer matches its recorded state");
			}
			db.run("DELETE FROM steps WHERE idx >= ?", [checkpoint.steps]);
			db.run("DELETE FROM gen_metadata WHERE idx >= ?", [checkpoint.generations]);
			db.run("DELETE FROM executor_metadata WHERE idx >= ?", [checkpoint.executions]);
			if (hasTable(db, "battle_mode_infos")) {
				db.run("DELETE FROM battle_mode_infos");
			}
		})();
		db.run("PRAGMA wal_checkpoint(TRUNCATE)");
	} finally {
		db.close();
	}
	rmSync(`${store}.ledger`, { force: true });
}

/**
 * Fork conversation `sourceId` from account directory `from` into `to` under a new id: whole, or rewound
 * to a checkpoint previously recorded for the matching transcript. agy stores carry no account identity.
 * VACUUM INTO includes the source WAL. All truncation and identity changes affect only the copy,
 * matching agy's native `dbTrajectory.Branch` layout (`trajectory_meta`, `parent_references`,
 * `trajectory_metadata_blob`, and truncated step/metadata tables).
 */
export function forkConversation(
	from: string,
	sourceId: string,
	to: string,
	at?: { checkpoint: AntigravityCliCheckpoint; digest: string },
): string {
	const store = conversationStorePath(from, sourceId);
	let fingerprint: string | undefined;
	if (at) {
		assertCheckpoint(at.checkpoint);
		fingerprint = DIGEST.test(at.digest)
			? readRecordedCheckpoint(from, sourceId, store, at.checkpoint, at.digest)?.record.fingerprint
			: undefined;
		if (!fingerprint) {
			throw new Error("Antigravity CLI checkpoint was not recorded for this transcript");
		}
	}
	const forkId = crypto.randomUUID();
	const target = conversationStorePath(to, forkId);
	try {
		mkdirSync(path.dirname(target), { recursive: true });
		vacuumInto(store, sourceId, target);
		let forkFingerprint: string | undefined;
		const fork = new Database(target, { readwrite: true, create: false });
		try {
			forkFingerprint = fork.transaction(() => {
				const meta = assertIdentity(fork, sourceId);
				if (at) {
					const { checkpoint } = at;
					const current = highWaterMarks(fork);
					if (
						checkpoint.steps > current.steps ||
						checkpoint.generations > current.generations ||
						checkpoint.executions > current.executions
					) {
						throw new Error("Antigravity CLI checkpoint exceeds its conversation store");
					}
					if (prefixFingerprint(fork, checkpoint) !== fingerprint) {
						throw new Error("Antigravity CLI checkpoint history no longer matches its recorded state");
					}
					const branchStepIndex = checkpoint.steps - 1;
					const lastStepRow = fork
						.query<{ step_type: number }, [number]>("SELECT step_type FROM steps WHERE idx = ?")
						.get(branchStepIndex);
					const lastStepType = lastStepRow?.step_type ?? 0;

					// Keep ancestor references up to the branch point and append the parent reference,
					// matching agy's CalculateParentReferences + SetParentRefs.
					const existingRefs = fork
						.query<{ idx: number; data: Uint8Array }, []>("SELECT idx, data FROM parent_references ORDER BY idx")
						.all();
					const keptRefs = existingRefs
						.map(row => row.data)
						.filter(data => {
							const refStep = readParentReferenceStepIndex(data);
							return refStep === undefined || refStep <= branchStepIndex;
						});
					keptRefs.push(
						encodeParentReference({
							trajectoryId: meta.trajectory_id,
							stepIndex: branchStepIndex,
							trajectoryType: meta.trajectory_type,
							stepType: lastStepType,
							referenceType: REFERENCE_TYPE_FORK,
							conversationId: sourceId,
						}),
					);
					fork.run("DELETE FROM parent_references");
					for (let idx = 0; idx < keptRefs.length; idx++) {
						fork.run("INSERT INTO parent_references (idx, data) VALUES (?, ?)", [idx, keptRefs[idx]!]);
					}

					fork.run("DELETE FROM steps WHERE idx >= ?", [checkpoint.steps]);
					fork.run("DELETE FROM gen_metadata WHERE idx >= ?", [checkpoint.generations]);
					fork.run("DELETE FROM executor_metadata WHERE idx >= ?", [checkpoint.executions]);
					if (hasTable(fork, "battle_mode_infos")) {
						fork.run("DELETE FROM battle_mode_infos");
					}
				}
				fork.run("UPDATE trajectory_meta SET cascade_id = ?, trajectory_id = ?", [forkId, crypto.randomUUID()]);

				if (hasTable(fork, "trajectory_metadata_blob")) {
					const blobRow = fork
						.query<{ data: Uint8Array }, []>("SELECT data FROM trajectory_metadata_blob WHERE id = 'main'")
						.get();
					if (blobRow?.data) {
						const patched = patchTrajectoryMetadataBlob(blobRow.data, {
							createdAtMs: Date.now(),
							initializationStateId: crypto.randomUUID(),
							conversationId: forkId,
						});
						fork.run("UPDATE trajectory_metadata_blob SET data = ? WHERE id = 'main'", [patched]);
					}
				}
				return at ? prefixFingerprint(fork, at.checkpoint) : undefined;
			})();
		} finally {
			fork.close();
		}
		if (at && forkFingerprint) {
			appendCheckpointRecord(to, forkId, {
				digest: at.digest,
				checkpoint: at.checkpoint,
				fingerprint: forkFingerprint,
			});
		} else {
			// Identical step, reference and metadata rows keep every recorded checkpoint valid in the copy.
			copyCheckpointRecords(from, sourceId, store, to, forkId);
		}
		return forkId;
	} catch (error) {
		for (const suffix of ["", "-wal", "-shm", ".checkpoints"]) rmSync(`${target}${suffix}`, { force: true });
		rmSync(checkpointRecordPath(to, forkId), { force: true });
		throw error;
	}
}

/** The account directory, `geminiDir` first, then its siblings under the same agy root, that holds conversation `id`. */
export function locateConversation(geminiDir: string, id: string): string | undefined {
	if (existsSync(conversationStorePath(geminiDir, id))) return geminiDir;
	const root = path.dirname(geminiDir);
	let accounts: string[];
	try {
		accounts = readdirSync(root);
	} catch (error) {
		if (isEnoent(error)) return undefined;
		throw error;
	}
	for (const account of accounts) {
		const dir = path.join(root, account);
		if (existsSync(conversationStorePath(dir, id))) return dir;
	}
	return undefined;
}

/** Record that the conversation holds `ledger`, whose entries before `at` were already recorded. */
export function appendLedger(geminiDir: string, id: string, ledger: Ledger, at: number): void {
	const record = { at, entries: ledger.entries.slice(at), pending: ledger.pendingToolCallId };
	// Leading newline: a record never joins a torn one left by an interrupted append.
	appendFileSync(`${conversationStorePath(geminiDir, id)}.ledger`, `\n${JSON.stringify(record)}\n`, {
		mode: 0o600,
	});
}

/** The last ledger recorded for the conversation; torn records are skipped, gaps end it. */
export function readLedger(geminiDir: string, id: string): Ledger | undefined {
	let records: string;
	try {
		records = readFileSync(`${conversationStorePath(geminiDir, id)}.ledger`, "utf8");
	} catch (error) {
		if (isEnoent(error)) return undefined;
		throw error;
	}
	let ledger: Ledger | undefined;
	for (const line of records.split("\n")) {
		if (!line) continue;
		let record: unknown;
		try {
			record = JSON.parse(line);
		} catch {
			continue;
		}
		if (!isRecord(record) || !Array.isArray(record.entries)) break;
		const entries = ledger?.entries ?? [];
		const at = record.at;
		if (typeof at !== "number" || !Number.isSafeInteger(at) || at < 0 || at > entries.length) break;
		entries.length = at;
		for (const entry of record.entries as LedgerEntry[]) entries.push(entry);
		ledger = { entries, pendingToolCallId: typeof record.pending === "string" ? record.pending : undefined };
	}
	return ledger;
}

/** Remove only the validated conversation's store, host sidecars and per-conversation artifacts. */
export async function deleteConversation(geminiDir: string, id: string): Promise<void> {
	const store = conversationStorePath(geminiDir, id);
	const appDir = path.join(geminiDir, "antigravity-cli");
	await Promise.all([
		...["", "-wal", "-shm", ".checkpoints", ".ledger"].map(suffix => fs.rm(`${store}${suffix}`, { force: true })),
		fs.rm(checkpointRecordPath(geminiDir, id), { force: true }),
		fs.rm(path.join(appDir, "brain", id), { recursive: true, force: true }),
		fs.rm(path.join(appDir, "annotations", `${id}.pbtxt`), { force: true }),
	]);
}

/** WAL-inclusive copy of a validated store. */
function vacuumInto(store: string, id: string, target: string): void {
	// Not query-only: SQLite refuses `VACUUM INTO` on a query-only connection.
	const source = openSqliteReader(store, { queryOnly: false });
	try {
		assertIdentity(source, id);
		source.run("VACUUM INTO ?", [target]);
	} finally {
		source.close();
	}
}

interface RecordedCheckpoint {
	digest: string;
	checkpoint: AntigravityCliCheckpoint;
	fingerprint: string;
	ownerSessionId?: string;
}

function appendCheckpointRecord(geminiDir: string, id: string, record: RecordedCheckpoint): void {
	const file = checkpointRecordPath(geminiDir, id);
	mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
	appendFileSync(file, `${JSON.stringify(record)}\n`, { mode: 0o600 });
}

/** Carry the source's checkpoint records, current and legacy, over to an unmodified copy. */
function copyCheckpointRecords(from: string, sourceId: string, store: string, to: string, forkId: string): void {
	let records = "";
	for (const candidate of [`${store}.checkpoints`, checkpointRecordPath(from, sourceId)]) {
		let text: string;
		try {
			text = readFileSync(candidate, "utf8");
		} catch (error) {
			if (isEnoent(error)) continue;
			throw error;
		}
		records += text.endsWith("\n") || text.length === 0 ? text : `${text}\n`;
	}
	if (records.length === 0) return;
	const file = checkpointRecordPath(to, forkId);
	mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
	appendFileSync(file, records, { mode: 0o600 });
}

function assertCheckpoint(value: AntigravityCliCheckpoint): void {
	if (![value.steps, value.generations, value.executions].every(count => Number.isSafeInteger(count) && count > 0)) {
		throw new Error("Antigravity CLI checkpoint must contain completed conversation rows");
	}
}

function assertIdentity(db: Database, id: string): TrajectoryMetaRow {
	const rows = db
		.query<TrajectoryMetaRow, []>("SELECT cascade_id, trajectory_id, trajectory_type FROM trajectory_meta")
		.all();
	if (rows.length !== 1 || rows[0]?.cascade_id !== id)
		throw new Error("Antigravity CLI conversation identity mismatch");
	return rows[0];
}

function hasTable(db: Database, name: string): boolean {
	return (
		db
			.query<{ name: string }, [string]>("SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?")
			.get(name) !== null
	);
}

function parseCheckpointRecord(line: string): RecordedCheckpoint | undefined {
	if (!line) return undefined;
	let record: unknown;
	try {
		record = JSON.parse(line);
	} catch {
		/* An incomplete trailing record is not a checkpoint. */
		return undefined;
	}
	if (
		!isRecord(record) ||
		typeof record.digest !== "string" ||
		!DIGEST.test(record.digest) ||
		!isRecord(record.checkpoint) ||
		typeof record.fingerprint !== "string" ||
		!record.fingerprint.startsWith(FINGERPRINT_PREFIX)
	) {
		return undefined;
	}
	const { steps, generations, executions } = record.checkpoint;
	if (
		typeof steps !== "number" ||
		typeof generations !== "number" ||
		typeof executions !== "number" ||
		![steps, generations, executions].every(count => Number.isSafeInteger(count) && count > 0)
	) {
		return undefined;
	}
	const ownerSessionId =
		typeof record.ownerSessionId === "string" && record.ownerSessionId.length > 0 ? record.ownerSessionId : undefined;
	return {
		digest: record.digest,
		checkpoint: { steps, generations, executions },
		fingerprint: record.fingerprint,
		...(ownerSessionId ? { ownerSessionId } : {}),
	};
}

function readRecordedCheckpoint(
	geminiDir: string,
	id: string,
	store: string,
	checkpoint: AntigravityCliCheckpoint,
	digest: string,
): { record: RecordedCheckpoint; isLatestCheckpoint: boolean } | undefined {
	let matched: RecordedCheckpoint | undefined;
	let hasLater = false;
	for (const candidate of [checkpointRecordPath(geminiDir, id), `${store}.checkpoints`]) {
		let records: string;
		try {
			records = readFileSync(candidate, "utf8");
		} catch {
			continue;
		}
		const lines = records.split("\n");
		for (let index = lines.length - 1; index >= 0; index--) {
			const record = parseCheckpointRecord(lines[index]!);
			if (!record) continue;
			if (
				record.checkpoint.steps > checkpoint.steps ||
				record.checkpoint.generations > checkpoint.generations ||
				record.checkpoint.executions > checkpoint.executions
			) {
				hasLater = true;
			}
			if (
				!matched &&
				record.digest === digest &&
				record.checkpoint.steps === checkpoint.steps &&
				record.checkpoint.generations === checkpoint.generations &&
				record.checkpoint.executions === checkpoint.executions
			) {
				matched = record;
			}
		}
	}
	return matched ? { record: matched, isLatestCheckpoint: !hasLater } : undefined;
}

function prefixFingerprint(db: Database, checkpoint: AntigravityCliCheckpoint): string {
	const hash = new Bun.SHA256();
	const tables = [
		["steps", checkpoint.steps],
		["parent_references", Number.MAX_SAFE_INTEGER],
		["gen_metadata", checkpoint.generations],
		["executor_metadata", checkpoint.executions],
	] as const;
	for (const [table, end] of tables) {
		hash.update(table);
		// agy compacts generation blobs in place after recording later generations.
		const columns = table === "gen_metadata" ? "idx" : "*";
		for (const row of db
			.query<Record<string, unknown>, [number]>(`SELECT ${columns} FROM ${table} WHERE idx < ? ORDER BY idx`)
			.iterate(end)) {
			for (const key of Object.keys(row).sort()) {
				hash.update(JSON.stringify(key));
				const value = row[key];
				if (value instanceof Uint8Array) {
					// Native steps contain protobuf blobs: hash bytes directly, not a huge JSON byte dictionary.
					hash.update(`blob:${value.byteLength}:`);
					hash.update(value);
				} else {
					const text = value === null ? "null" : String(value);
					hash.update(`${typeof value}:${text.length}:${text}`);
				}
			}
			hash.update("\n");
		}
	}
	return FINGERPRINT_PREFIX + hash.digest("hex");
}

function highWaterMarks(db: Database): AntigravityCliCheckpoint {
	return {
		steps: nextIndex(db, "steps"),
		generations: nextIndex(db, "gen_metadata"),
		executions: nextIndex(db, "executor_metadata"),
	};
}

/** SQLite indexes are append-order high-water marks, not row counts. */
function nextIndex(db: Database, table: "steps" | "gen_metadata" | "executor_metadata"): number {
	const row = db.query<{ next: number }, []>(`SELECT coalesce(max(idx) + 1, 0) AS next FROM ${table}`).get();
	return row?.next ?? 0;
}
function encodeVarint(value: number | bigint): Uint8Array {
	let remaining = typeof value === "bigint" ? value : BigInt(value);
	if (remaining < 0n) remaining = BigInt.asUintN(64, remaining);
	const out: number[] = [];
	do {
		let byte = Number(remaining & 0x7fn);
		remaining >>= 7n;
		if (remaining !== 0n) byte |= 0x80;
		out.push(byte);
	} while (remaining !== 0n);
	return Uint8Array.from(out);
}

function concatBytes(chunks: readonly Uint8Array[]): Uint8Array {
	let total = 0;
	for (const chunk of chunks) total += chunk.length;
	const out = new Uint8Array(total);
	let offset = 0;
	for (const chunk of chunks) {
		out.set(chunk, offset);
		offset += chunk.length;
	}
	return out;
}

function encodeVarintField(field: number, value: number | bigint): Uint8Array {
	return concatBytes([encodeVarint((field << 3) | 0), encodeVarint(value)]);
}

function encodeBytesField(field: number, bytes: Uint8Array): Uint8Array {
	return concatBytes([encodeVarint((field << 3) | 2), encodeVarint(bytes.length), bytes]);
}

function encodeStringField(field: number, value: string): Uint8Array {
	return encodeBytesField(field, Buffer.from(value, "utf8"));
}

function encodeTimestamp(nowMs: number): Uint8Array {
	const seconds = Math.floor(nowMs / 1000);
	const nanos = (nowMs % 1000) * 1_000_000;
	const parts = [encodeVarintField(1, seconds)];
	if (nanos > 0) parts.push(encodeVarintField(2, nanos));
	return concatBytes(parts);
}

/** Encode agy's `exa.cortex_pb.CortexTrajectoryReference` stored in `parent_references`. */
function encodeParentReference(ref: {
	trajectoryId: string;
	stepIndex: number;
	trajectoryType: number;
	stepType: number;
	referenceType: number;
	conversationId: string;
}): Uint8Array {
	const parts: Uint8Array[] = [];
	if (ref.trajectoryId) parts.push(encodeStringField(1, ref.trajectoryId));
	if (ref.stepIndex !== 0) parts.push(encodeVarintField(2, ref.stepIndex));
	if (ref.trajectoryType !== 0) parts.push(encodeVarintField(3, ref.trajectoryType));
	if (ref.stepType !== 0) parts.push(encodeVarintField(4, ref.stepType));
	if (ref.referenceType !== 0) parts.push(encodeVarintField(5, ref.referenceType));
	if (ref.conversationId) parts.push(encodeStringField(6, ref.conversationId));
	return concatBytes(parts);
}

interface RawProtoField {
	field: number;
	wireType: number;
	raw: Uint8Array;
	varint?: bigint;
}

function parseProtoFields(data: Uint8Array): RawProtoField[] | undefined {
	const fields: RawProtoField[] = [];
	let pos = 0;
	const readVarint = (): bigint | undefined => {
		let value = 0n;
		let shift = 0n;
		while (pos < data.length && shift < 64n) {
			const byte = data[pos++]!;
			value |= BigInt(byte & 0x7f) << shift;
			if ((byte & 0x80) === 0) return value;
			shift += 7n;
		}
		return undefined;
	};
	while (pos < data.length) {
		const start = pos;
		const tag = readVarint();
		if (tag === undefined) return undefined;
		const field = Number(tag >> 3n);
		const wireType = Number(tag & 7n);
		let varint: bigint | undefined;
		if (wireType === 0) {
			varint = readVarint();
			if (varint === undefined) return undefined;
		} else if (wireType === 1) {
			if (pos + 8 > data.length) return undefined;
			pos += 8;
		} else if (wireType === 2) {
			const len = readVarint();
			if (len === undefined) return undefined;
			const size = Number(len);
			if (!Number.isSafeInteger(size) || size < 0 || pos + size > data.length) return undefined;
			pos += size;
		} else if (wireType === 5) {
			if (pos + 4 > data.length) return undefined;
			pos += 4;
		} else {
			return undefined;
		}
		fields.push({ field, wireType, raw: data.subarray(start, pos), varint });
	}
	return fields;
}

function readParentReferenceStepIndex(data: Uint8Array): number | undefined {
	const fields = parseProtoFields(data);
	if (!fields) return undefined;
	let stepIndex = 0;
	for (const entry of fields) {
		if (entry.field === 2 && entry.wireType === 0 && entry.varint !== undefined) {
			stepIndex = Number(entry.varint);
		}
	}
	return stepIndex;
}

/**
 * Rewrite `CortexTrajectoryMetadata` fields 2 (`created_at`), 3 (`initialization_state_id`),
 * and 6 (`conversation_id`) while preserving every other field verbatim.
 */
function patchTrajectoryMetadataBlob(
	data: Uint8Array,
	updates: { createdAtMs: number; initializationStateId: string; conversationId: string },
): Uint8Array {
	const fields = parseProtoFields(data);
	if (!fields) return data;
	const replacements = new Map<number, Uint8Array>([
		[2, encodeBytesField(2, encodeTimestamp(updates.createdAtMs))],
		[3, encodeStringField(3, updates.initializationStateId)],
		[6, encodeStringField(6, updates.conversationId)],
	]);
	const seen = new Set<number>();
	const out: Uint8Array[] = [];
	for (const entry of fields) {
		const replacement = replacements.get(entry.field);
		if (replacement) {
			if (!seen.has(entry.field)) {
				seen.add(entry.field);
				out.push(replacement);
			}
		} else {
			out.push(entry.raw);
		}
	}
	for (const [field, replacement] of replacements) {
		if (!seen.has(field)) out.push(replacement);
	}
	return concatBytes(out);
}
