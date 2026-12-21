import { constants, Database } from "bun:sqlite";
import { afterEach, describe, expect, it } from "bun:test";
import { createHash } from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
	appendLedger,
	configureAgyConversationSweep,
	conversationStorePath,
	forkConversation,
	inspectConversationCheckpoint,
	inspectConversationRestore,
	readConversationCheckpoint,
	readLedger,
	sweepConversations,
	truncateConversationInPlace,
} from "@oh-my-pi/pi-ai/providers/antigravity-cli/conversation-store";

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

const tempDirs: string[] = [];

afterEach(() => {
	while (tempDirs.length > 0) {
		fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
	}
});

function makeGeminiDir(): string {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-conv-store-test-"));
	tempDirs.push(dir);
	return dir;
}

function digestFor(label: string): string {
	return createHash("sha256").update(label).digest("hex");
}

// Independent protobuf helpers to build fixtures and decode wire output without touching internals.
function encodeVarint(value: number | bigint): Uint8Array {
	let v = typeof value === "bigint" ? value : BigInt(value);
	const out: number[] = [];
	do {
		let b = Number(v & 0x7fn);
		v >>= 7n;
		if (v !== 0n) b |= 0x80;
		out.push(b);
	} while (v !== 0n);
	return Uint8Array.from(out);
}

function concatBytes(parts: readonly Uint8Array[]): Uint8Array {
	const total = parts.reduce((sum, part) => sum + part.length, 0);
	const out = new Uint8Array(total);
	let offset = 0;
	for (const part of parts) {
		out.set(part, offset);
		offset += part.length;
	}
	return out;
}

function pbVarint(field: number, value: number | bigint): Uint8Array {
	return concatBytes([encodeVarint((field << 3) | 0), encodeVarint(value)]);
}

function pbFixed64(field: number, bytes: Uint8Array): Uint8Array {
	if (bytes.length !== 8) throw new Error("fixed64 requires 8 bytes");
	return concatBytes([encodeVarint((field << 3) | 1), bytes]);
}

function pbBytes(field: number, bytes: Uint8Array): Uint8Array {
	return concatBytes([encodeVarint((field << 3) | 2), encodeVarint(bytes.length), bytes]);
}

function pbString(field: number, text: string): Uint8Array {
	return pbBytes(field, Buffer.from(text, "utf8"));
}

function pbFixed32(field: number, bytes: Uint8Array): Uint8Array {
	if (bytes.length !== 4) throw new Error("fixed32 requires 4 bytes");
	return concatBytes([encodeVarint((field << 3) | 5), bytes]);
}

interface DecodedField {
	field: number;
	wireType: number;
	varint?: bigint;
	bytes?: Uint8Array;
}

function decodeProto(data: Uint8Array): DecodedField[] {
	const out: DecodedField[] = [];
	let pos = 0;
	const readVarint = (): bigint => {
		let value = 0n;
		let shift = 0n;
		while (pos < data.length) {
			const byte = data[pos++]!;
			value |= BigInt(byte & 0x7f) << shift;
			if ((byte & 0x80) === 0) return value;
			shift += 7n;
		}
		throw new Error("Truncated varint in protobuf payload");
	};
	while (pos < data.length) {
		const tag = readVarint();
		const field = Number(tag >> 3n);
		const wireType = Number(tag & 7n);
		if (wireType === 0) {
			out.push({ field, wireType, varint: readVarint() });
		} else if (wireType === 1) {
			out.push({ field, wireType, bytes: data.slice(pos, pos + 8) });
			pos += 8;
		} else if (wireType === 2) {
			const len = Number(readVarint());
			out.push({ field, wireType, bytes: data.slice(pos, pos + len) });
			pos += len;
		} else if (wireType === 5) {
			out.push({ field, wireType, bytes: data.slice(pos, pos + 4) });
			pos += 4;
		} else {
			throw new Error(`Unsupported wire type ${wireType}`);
		}
	}
	return out;
}

function encodeParentRef(ref: {
	trajectoryId: string;
	stepIndex: number;
	trajectoryType?: number;
	stepType?: number;
	referenceType?: number;
	conversationId: string;
}): Uint8Array {
	const parts: Uint8Array[] = [pbString(1, ref.trajectoryId)];
	if (ref.stepIndex !== 0) parts.push(pbVarint(2, ref.stepIndex));
	if (ref.trajectoryType) parts.push(pbVarint(3, ref.trajectoryType));
	if (ref.stepType) parts.push(pbVarint(4, ref.stepType));
	if (ref.referenceType) parts.push(pbVarint(5, ref.referenceType));
	parts.push(pbString(6, ref.conversationId));
	return concatBytes(parts);
}

interface SeedOptions {
	geminiDir: string;
	conversationId?: string;
	trajectoryId?: string;
	trajectoryType?: number;
	steps?: { idx: number; stepType: number; data: Uint8Array }[];
	parentReferences?: { idx: number; data: Uint8Array }[];
	generations?: { idx: number; data: Uint8Array }[];
	executions?: { idx: number; data: Uint8Array }[];
	battleModeInfos?: { idx: number; data: Uint8Array }[];
	metadataBlob?: Uint8Array;
}

function seedConversationDb(options: SeedOptions): {
	conversationId: string;
	trajectoryId: string;
	trajectoryType: number;
	storePath: string;
} {
	const conversationId = options.conversationId ?? crypto.randomUUID();
	const trajectoryId = options.trajectoryId ?? crypto.randomUUID();
	const trajectoryType = options.trajectoryType ?? 7;
	const storePath = conversationStorePath(options.geminiDir, conversationId);
	fs.mkdirSync(path.dirname(storePath), { recursive: true });

	const db = new Database(storePath);
	try {
		db.run("PRAGMA journal_mode = WAL");
		db.run(`
			CREATE TABLE trajectory_meta (
				cascade_id TEXT NOT NULL,
				trajectory_id TEXT NOT NULL,
				trajectory_type INTEGER NOT NULL
			);
			CREATE TABLE steps (
				idx INTEGER PRIMARY KEY,
				step_type INTEGER NOT NULL,
				data BLOB NOT NULL
			);
			CREATE TABLE parent_references (
				idx INTEGER PRIMARY KEY,
				data BLOB NOT NULL
			);
			CREATE TABLE gen_metadata (
				idx INTEGER PRIMARY KEY,
				data BLOB NOT NULL
			);
			CREATE TABLE executor_metadata (
				idx INTEGER PRIMARY KEY,
				data BLOB NOT NULL
			);
		`);
		db.run("INSERT INTO trajectory_meta (cascade_id, trajectory_id, trajectory_type) VALUES (?, ?, ?)", [
			conversationId,
			trajectoryId,
			trajectoryType,
		]);

		const steps = options.steps ?? [
			{ idx: 0, stepType: 10, data: Buffer.from("step-0") },
			{ idx: 1, stepType: 20, data: Buffer.from("step-1") },
		];
		for (const row of steps) {
			db.run("INSERT INTO steps (idx, step_type, data) VALUES (?, ?, ?)", [row.idx, row.stepType, row.data]);
		}
		for (const row of options.parentReferences ?? []) {
			db.run("INSERT INTO parent_references (idx, data) VALUES (?, ?)", [row.idx, row.data]);
		}
		const generations = options.generations ?? [{ idx: 0, data: Buffer.from("gen-0") }];
		for (const row of generations) {
			db.run("INSERT INTO gen_metadata (idx, data) VALUES (?, ?)", [row.idx, row.data]);
		}
		const executions = options.executions ?? [{ idx: 0, data: Buffer.from("exec-0") }];
		for (const row of executions) {
			db.run("INSERT INTO executor_metadata (idx, data) VALUES (?, ?)", [row.idx, row.data]);
		}
		if (options.battleModeInfos !== undefined) {
			db.run("CREATE TABLE battle_mode_infos (idx INTEGER PRIMARY KEY, data BLOB NOT NULL)");
			for (const row of options.battleModeInfos) {
				db.run("INSERT INTO battle_mode_infos (idx, data) VALUES (?, ?)", [row.idx, row.data]);
			}
		}
		if (options.metadataBlob !== undefined) {
			db.run("CREATE TABLE trajectory_metadata_blob (id TEXT PRIMARY KEY, data BLOB NOT NULL)");
			db.run("INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?)", [options.metadataBlob]);
		}
	} finally {
		db.close();
	}

	return { conversationId, trajectoryId, trajectoryType, storePath };
}

describe("antigravity-cli conversation-store checkpoints", () => {
	it("writes checkpoint records under omp-checkpoints/ outside agy's conversations dir and distinguishes tip vs rewind", () => {
		const geminiDir = makeGeminiDir();
		const { conversationId, storePath } = seedConversationDb({ geminiDir });
		const digest = digestFor("turn-1");

		const checkpoint = readConversationCheckpoint(geminiDir, conversationId, digest);
		expect(checkpoint).toEqual({ steps: 2, generations: 1, executions: 1 });

		const ompCheckpointFile = path.join(geminiDir, "omp-checkpoints", `${conversationId}.jsonl`);
		expect(fs.existsSync(ompCheckpointFile)).toBe(true);
		expect(fs.existsSync(`${storePath}.checkpoints`)).toBe(false);
		const conversationsEntries = fs.readdirSync(path.join(geminiDir, "antigravity-cli", "conversations"));
		expect(conversationsEntries.filter(name => name.endsWith(".checkpoints"))).toEqual([]);

		// Immediately after recording, the checkpoint sits at the DB's tip.
		expect(inspectConversationCheckpoint(geminiDir, conversationId, checkpoint, digest)).toBe("tip");

		// Appending a later step advances the DB past the checkpoint -> rewind.
		const db = new Database(storePath);
		try {
			db.run("INSERT INTO steps (idx, step_type, data) VALUES (2, 30, ?)", [Buffer.from("step-2")]);
		} finally {
			db.close();
		}
		expect(inspectConversationCheckpoint(geminiDir, conversationId, checkpoint, digest)).toBe("rewind");
	});

	it("falls back to reading legacy <store>.checkpoints files when omp-checkpoints/ has no record", () => {
		const geminiDir = makeGeminiDir();
		const { conversationId, storePath } = seedConversationDb({ geminiDir });
		const digest = digestFor("legacy-turn");

		const checkpoint = readConversationCheckpoint(geminiDir, conversationId, digest);
		const ompCheckpointFile = path.join(geminiDir, "omp-checkpoints", `${conversationId}.jsonl`);
		fs.renameSync(ompCheckpointFile, `${storePath}.checkpoints`);
		expect(fs.existsSync(ompCheckpointFile)).toBe(false);

		expect(inspectConversationCheckpoint(geminiDir, conversationId, checkpoint, digest)).toBe("tip");
	});

	it("rejects unknown digests, tampered prefix rows, and out-of-bounds checkpoints", () => {
		const geminiDir = makeGeminiDir();
		const { conversationId, storePath } = seedConversationDb({ geminiDir });
		const digest = digestFor("turn-1");
		const checkpoint = readConversationCheckpoint(geminiDir, conversationId, digest);

		// Unknown digest
		expect(() =>
			inspectConversationCheckpoint(geminiDir, conversationId, checkpoint, digestFor("different-turn")),
		).toThrow("not recorded");

		// Tampered prefix row in steps
		const db = new Database(storePath);
		try {
			db.run("UPDATE steps SET data = ? WHERE idx = 1", [Buffer.from("tampered-step-1")]);
		} finally {
			db.close();
		}
		expect(() => inspectConversationCheckpoint(geminiDir, conversationId, checkpoint, digest)).toThrow(
			"no longer matches",
		);

		// Restore original row, then delete it so checkpoint exceeds DB bounds
		const db2 = new Database(storePath);
		try {
			db2.run("UPDATE steps SET data = ? WHERE idx = 1", [Buffer.from("step-1")]);
			db2.run("DELETE FROM steps WHERE idx = 1");
		} finally {
			db2.close();
		}
		expect(() => inspectConversationCheckpoint(geminiDir, conversationId, checkpoint, digest)).toThrow(
			"exceeds its conversation store",
		);
	});

	it("persists ownerSessionId and reports ownedBySession only for matching non-empty session ids", () => {
		const geminiDir = makeGeminiDir();
		const { conversationId } = seedConversationDb({ geminiDir });
		const ownedDigest = digestFor("owned-turn");
		const ownedCheckpoint = readConversationCheckpoint(geminiDir, conversationId, ownedDigest, "session-alpha");

		const checkpointFile = path.join(geminiDir, "omp-checkpoints", `${conversationId}.jsonl`);
		const lines = fs.readFileSync(checkpointFile, "utf8").trim().split("\n");
		expect(JSON.parse(lines[0]!).ownerSessionId).toBe("session-alpha");

		expect(
			inspectConversationRestore(geminiDir, conversationId, ownedCheckpoint, ownedDigest, "session-alpha"),
		).toEqual({
			state: "tip",
			isLatestCheckpoint: true,
			ownedBySession: true,
		});
		expect(
			inspectConversationRestore(geminiDir, conversationId, ownedCheckpoint, ownedDigest, "session-beta"),
		).toEqual({
			state: "tip",
			isLatestCheckpoint: true,
			ownedBySession: false,
		});
		expect(inspectConversationRestore(geminiDir, conversationId, ownedCheckpoint, ownedDigest, "")).toEqual({
			state: "tip",
			isLatestCheckpoint: true,
			ownedBySession: false,
		});
		expect(inspectConversationRestore(geminiDir, conversationId, ownedCheckpoint, ownedDigest)).toEqual({
			state: "tip",
			isLatestCheckpoint: true,
			ownedBySession: false,
		});

		// Legacy / unowned checkpoint without ownerSessionId remains valid and reports ownedBySession: false.
		const legacy = seedConversationDb({ geminiDir });
		const legacyDigest = digestFor("legacy-unowned");
		const legacyCheckpoint = readConversationCheckpoint(geminiDir, legacy.conversationId, legacyDigest, "");
		const legacyFile = path.join(geminiDir, "omp-checkpoints", `${legacy.conversationId}.jsonl`);
		expect("ownerSessionId" in JSON.parse(fs.readFileSync(legacyFile, "utf8").trim())).toBe(false);
		expect(
			inspectConversationRestore(geminiDir, legacy.conversationId, legacyCheckpoint, legacyDigest, "session-alpha"),
		).toEqual({
			state: "tip",
			isLatestCheckpoint: true,
			ownedBySession: false,
		});
	});

	it("reports isLatestCheckpoint false whenever a later committed checkpoint exists", () => {
		const geminiDir = makeGeminiDir();
		const { conversationId, storePath } = seedConversationDb({ geminiDir });
		const digest1 = digestFor("turn-1");
		const checkpoint1 = readConversationCheckpoint(geminiDir, conversationId, digest1, "session-1");

		// Uncommitted rows past checkpoint1 do not introduce a later checkpoint.
		const db = new Database(storePath);
		try {
			db.run("INSERT INTO steps (idx, step_type, data) VALUES (2, 30, ?)", [Buffer.from("step-2")]);
			db.run("INSERT INTO gen_metadata (idx, data) VALUES (1, ?)", [Buffer.from("gen-1")]);
			db.run("INSERT INTO executor_metadata (idx, data) VALUES (1, ?)", [Buffer.from("exec-1")]);
		} finally {
			db.close();
		}
		expect(inspectConversationRestore(geminiDir, conversationId, checkpoint1, digest1, "session-1")).toEqual({
			state: "rewind",
			isLatestCheckpoint: true,
			ownedBySession: true,
		});

		// Recording a second committed checkpoint marks checkpoint1 as no longer latest.
		const digest2 = digestFor("turn-2");
		const checkpoint2 = readConversationCheckpoint(geminiDir, conversationId, digest2, "session-1");
		expect(inspectConversationRestore(geminiDir, conversationId, checkpoint1, digest1, "session-1")).toEqual({
			state: "rewind",
			isLatestCheckpoint: false,
			ownedBySession: true,
		});
		expect(inspectConversationRestore(geminiDir, conversationId, checkpoint2, digest2, "session-1")).toEqual({
			state: "tip",
			isLatestCheckpoint: true,
			ownedBySession: true,
		});
	});

	it("truncates uncommitted trailing rows in place, preserves identity/metadata/refs, removes stale ledger, and refuses when a later checkpoint exists", () => {
		const geminiDir = makeGeminiDir();
		const metadataBlob = concatBytes([pbString(1, "workspace-root"), pbString(6, "kept-id")]);
		const parentRef = encodeParentRef({
			trajectoryId: crypto.randomUUID(),
			stepIndex: 0,
			trajectoryType: 7,
			stepType: 10,
			referenceType: 2,
			conversationId: crypto.randomUUID(),
		});
		const { conversationId, trajectoryId, storePath } = seedConversationDb({
			geminiDir,
			parentReferences: [{ idx: 0, data: parentRef }],
			battleModeInfos: [{ idx: 0, data: Buffer.from("battle-0") }],
			metadataBlob,
		});
		const digest1 = digestFor("turn-1");
		const checkpoint1 = readConversationCheckpoint(geminiDir, conversationId, digest1, "session-1");

		// Simulate an aborted/errored turn leaving trailing uncommitted rows and a stale ledger.
		const db = new Database(storePath);
		try {
			db.run("INSERT INTO steps (idx, step_type, data) VALUES (2, 30, ?), (3, 40, ?)", [
				Buffer.from("uncommitted-step-2"),
				Buffer.from("uncommitted-step-3"),
			]);
			db.run("INSERT INTO gen_metadata (idx, data) VALUES (1, ?)", [Buffer.from("uncommitted-gen-1")]);
			db.run("INSERT INTO executor_metadata (idx, data) VALUES (1, ?)", [Buffer.from("uncommitted-exec-1")]);
			db.run("INSERT INTO battle_mode_infos (idx, data) VALUES (1, ?)", [Buffer.from("battle-1")]);
		} finally {
			db.close();
		}
		appendLedger(
			geminiDir,
			conversationId,
			{ entries: [{ role: "user", digest: digestFor("stale"), exactDigest: digestFor("stale") }] },
			0,
		);
		expect(fs.existsSync(`${storePath}.ledger`)).toBe(true);
		expect(inspectConversationRestore(geminiDir, conversationId, checkpoint1, digest1, "session-1")).toEqual({
			state: "rewind",
			isLatestCheckpoint: true,
			ownedBySession: true,
		});

		truncateConversationInPlace(geminiDir, conversationId, { checkpoint: checkpoint1, digest: digest1 });

		// Stale ledger removed and restore inspection now sees tip.
		expect(fs.existsSync(`${storePath}.ledger`)).toBe(false);
		expect(readLedger(geminiDir, conversationId)).toBeUndefined();
		expect(inspectConversationRestore(geminiDir, conversationId, checkpoint1, digest1, "session-1")).toEqual({
			state: "tip",
			isLatestCheckpoint: true,
			ownedBySession: true,
		});

		// Verify DB contents: identity, metadata blob, and parent_references preserved; trailing rows + battle_mode_infos cleared.
		const after = new Database(storePath, { readonly: true });
		try {
			expect(after.query("SELECT cascade_id, trajectory_id FROM trajectory_meta").all()).toEqual([
				{ cascade_id: conversationId, trajectory_id: trajectoryId },
			]);
			expect(after.query("SELECT idx FROM steps ORDER BY idx").all()).toEqual([{ idx: 0 }, { idx: 1 }]);
			expect(after.query("SELECT idx FROM gen_metadata ORDER BY idx").all()).toEqual([{ idx: 0 }]);
			expect(after.query("SELECT idx FROM executor_metadata ORDER BY idx").all()).toEqual([{ idx: 0 }]);
			expect(after.query("SELECT idx FROM battle_mode_infos").all()).toEqual([]);
			expect(after.query("SELECT idx, data FROM parent_references ORDER BY idx").all()).toEqual([
				{ idx: 0, data: parentRef },
			]);
			expect(after.query("SELECT data FROM trajectory_metadata_blob WHERE id = 'main'").get()).toEqual({
				data: metadataBlob,
			});
		} finally {
			after.close();
		}

		// Now commit a later turn checkpoint: truncating back to checkpoint1 must throw and leave DB intact.
		const dbLater = new Database(storePath);
		try {
			dbLater.run("INSERT INTO steps (idx, step_type, data) VALUES (2, 30, ?)", [Buffer.from("committed-step-2")]);
			dbLater.run("INSERT INTO gen_metadata (idx, data) VALUES (1, ?)", [Buffer.from("committed-gen-1")]);
			dbLater.run("INSERT INTO executor_metadata (idx, data) VALUES (1, ?)", [Buffer.from("committed-exec-1")]);
		} finally {
			dbLater.close();
		}
		readConversationCheckpoint(geminiDir, conversationId, digestFor("turn-2"), "session-1");

		expect(() =>
			truncateConversationInPlace(geminiDir, conversationId, { checkpoint: checkpoint1, digest: digest1 }),
		).toThrow("later committed checkpoint");

		const stillIntact = new Database(storePath, { readonly: true });
		try {
			expect(stillIntact.query("SELECT idx FROM steps ORDER BY idx").all()).toEqual([
				{ idx: 0 },
				{ idx: 1 },
				{ idx: 2 },
			]);
		} finally {
			stillIntact.close();
		}
	});
});

describe("antigravity-cli conversation-store forkConversation", () => {
	it("produces an agy-synced rewind fork, patches metadata & parent_references, leaves source untouched, and supports fork-of-a-fork", () => {
		const geminiDir = makeGeminiDir();
		const ancestor0Id = crypto.randomUUID();
		const ancestor0Traj = crypto.randomUUID();
		const ancestor2Id = crypto.randomUUID();
		const ancestor2Traj = crypto.randomUUID();
		const ancestor3Id = crypto.randomUUID();
		const ancestor3Traj = crypto.randomUUID();
		const originalInitStateId = crypto.randomUUID();
		const sourceId = crypto.randomUUID();

		const keptField5Fixed64 = Uint8Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
		const keptField7Fixed32 = Uint8Array.from([9, 10, 11, 12]);
		const originalMetadataBlob = concatBytes([
			pbString(1, "workspace-root-kept"),
			pbBytes(2, pbVarint(1, 1_000)),
			pbString(3, originalInitStateId),
			pbVarint(4, 42),
			pbFixed64(5, keptField5Fixed64),
			pbString(6, sourceId),
			pbFixed32(7, keptField7Fixed32),
		]);

		// Place kept ancestor refs at idx >= checkpoint.steps (idx 10, 11) to prove filtering
		// is by protobuf step_index <= checkpoint.steps - 1, never by SQLite row idx.
		const refAtStep0 = encodeParentRef({
			trajectoryId: ancestor0Traj,
			stepIndex: 0,
			trajectoryType: 3,
			stepType: 11,
			referenceType: 2,
			conversationId: ancestor0Id,
		});
		const refAtBranchBoundary = encodeParentRef({
			trajectoryId: ancestor2Traj,
			stepIndex: 2,
			trajectoryType: 4,
			stepType: 25,
			referenceType: 2,
			conversationId: ancestor2Id,
		});
		const refPastBranch = encodeParentRef({
			trajectoryId: ancestor3Traj,
			stepIndex: 3,
			trajectoryType: 5,
			stepType: 35,
			referenceType: 2,
			conversationId: ancestor3Id,
		});

		const seeded = seedConversationDb({
			geminiDir,
			conversationId: sourceId,
			trajectoryType: 7,
			steps: [
				{ idx: 0, stepType: 10, data: Buffer.from("step-0") },
				{ idx: 1, stepType: 20, data: Buffer.from("step-1") },
				{ idx: 2, stepType: 25, data: Buffer.from("step-2-branch") },
			],
			parentReferences: [
				{ idx: 10, data: refAtStep0 },
				{ idx: 11, data: refAtBranchBoundary },
				{ idx: 12, data: refPastBranch },
			],
			generations: [
				{ idx: 0, data: Buffer.from("gen-0") },
				{ idx: 1, data: Buffer.from("gen-1") },
			],
			executions: [{ idx: 0, data: Buffer.from("exec-0") }],
			battleModeInfos: [{ idx: 0, data: Buffer.from("battle-0") }],
			metadataBlob: originalMetadataBlob,
		});

		const digest = digestFor("branch-point-transcript");
		const checkpoint = readConversationCheckpoint(geminiDir, sourceId, digest);
		expect(checkpoint).toEqual({ steps: 3, generations: 2, executions: 1 });

		// Advance source DB past the checkpoint so this is a rewind fork.
		const sourceWriter = new Database(seeded.storePath);
		try {
			sourceWriter.run("INSERT INTO steps (idx, step_type, data) VALUES (3, 35, ?), (4, 40, ?)", [
				Buffer.from("step-3"),
				Buffer.from("step-4"),
			]);
			sourceWriter.run("INSERT INTO gen_metadata (idx, data) VALUES (2, ?)", [Buffer.from("gen-2")]);
			sourceWriter.run("INSERT INTO executor_metadata (idx, data) VALUES (1, ?)", [Buffer.from("exec-1")]);
		} finally {
			sourceWriter.close();
		}

		expect(inspectConversationCheckpoint(geminiDir, sourceId, checkpoint, digest)).toBe("rewind");

		const beforeForkMs = Date.now();
		const forkId = forkConversation(geminiDir, sourceId, geminiDir, { checkpoint, digest });
		const afterForkMs = Date.now();

		expect(forkId).toMatch(UUID_RE);
		expect(forkId).not.toBe(sourceId);

		// Verify forked DB contents.
		const forkDb = new Database(conversationStorePath(geminiDir, forkId), { readonly: true });
		let forkTrajectoryId: string;
		try {
			// Truncated tables
			expect(forkDb.query<{ idx: number }, []>("SELECT idx FROM steps ORDER BY idx").all()).toEqual([
				{ idx: 0 },
				{ idx: 1 },
				{ idx: 2 },
			]);
			expect(forkDb.query<{ idx: number }, []>("SELECT idx FROM gen_metadata ORDER BY idx").all()).toEqual([
				{ idx: 0 },
				{ idx: 1 },
			]);
			expect(forkDb.query<{ idx: number }, []>("SELECT idx FROM executor_metadata ORDER BY idx").all()).toEqual([
				{ idx: 0 },
			]);

			// battle_mode_infos cleared
			expect(forkDb.query<{ count: number }, []>("SELECT count(*) AS count FROM battle_mode_infos").get()).toEqual({
				count: 0,
			});

			// trajectory_meta updated
			const meta = forkDb
				.query<{ cascade_id: string; trajectory_id: string; trajectory_type: number }, []>(
					"SELECT cascade_id, trajectory_id, trajectory_type FROM trajectory_meta",
				)
				.get();
			expect(meta).toBeDefined();
			expect(meta!.cascade_id).toBe(forkId);
			expect(meta!.trajectory_id).toMatch(UUID_RE);
			expect(meta!.trajectory_id).not.toBe(seeded.trajectoryId);
			expect(meta!.trajectory_type).toBe(7);
			forkTrajectoryId = meta!.trajectory_id;

			// parent_references: 2 kept ancestors (step_index 0 and 2, dropping step_index 3) + 1 appended FORK ref
			const refs = forkDb
				.query<{ idx: number; data: Uint8Array }, []>("SELECT idx, data FROM parent_references ORDER BY idx")
				.all();
			expect(refs.map(r => r.idx)).toEqual([0, 1, 2]);
			expect(Buffer.from(refs[0]!.data)).toEqual(Buffer.from(refAtStep0));
			expect(Buffer.from(refs[1]!.data)).toEqual(Buffer.from(refAtBranchBoundary));

			const appendedFields = decodeProto(refs[2]!.data);
			const fieldMap = new Map(appendedFields.map(f => [f.field, f]));
			expect(Buffer.from(fieldMap.get(1)!.bytes!).toString("utf8")).toBe(seeded.trajectoryId);
			expect(Number(fieldMap.get(2)!.varint)).toBe(2); // checkpoint.steps - 1
			expect(Number(fieldMap.get(3)!.varint)).toBe(7); // source trajectory_type
			expect(Number(fieldMap.get(4)!.varint)).toBe(25); // steps[2].step_type
			expect(Number(fieldMap.get(5)!.varint)).toBe(2); // CortexTrajectoryReferenceType.FORK
			expect(Buffer.from(fieldMap.get(6)!.bytes!).toString("utf8")).toBe(sourceId);

			// trajectory_metadata_blob: fields 2, 3, 6 rewritten; fields 1, 4, 5, 7 preserved verbatim
			const blobRow = forkDb
				.query<{ data: Uint8Array }, []>("SELECT data FROM trajectory_metadata_blob WHERE id = 'main'")
				.get();
			expect(blobRow).toBeDefined();
			const blobFields = new Map(decodeProto(blobRow!.data).map(f => [f.field, f]));
			expect(Buffer.from(blobFields.get(1)!.bytes!).toString("utf8")).toBe("workspace-root-kept");
			expect(Number(blobFields.get(4)!.varint)).toBe(42);
			expect(Buffer.from(blobFields.get(5)!.bytes!)).toEqual(Buffer.from(keptField5Fixed64));
			expect(Buffer.from(blobFields.get(7)!.bytes!)).toEqual(Buffer.from(keptField7Fixed32));

			const tsFields = new Map(decodeProto(blobFields.get(2)!.bytes!).map(f => [f.field, f]));
			const tsSeconds = Number(tsFields.get(1)!.varint);
			expect(tsSeconds).toBeGreaterThanOrEqual(Math.floor(beforeForkMs / 1000));
			expect(tsSeconds).toBeLessThanOrEqual(Math.ceil(afterForkMs / 1000));

			const newInitStateId = Buffer.from(blobFields.get(3)!.bytes!).toString("utf8");
			expect(newInitStateId).toMatch(UUID_RE);
			expect(newInitStateId).not.toBe(originalInitStateId);

			expect(Buffer.from(blobFields.get(6)!.bytes!).toString("utf8")).toBe(forkId);
		} finally {
			forkDb.close();
		}

		// Source DB must remain completely untouched.
		const sourceDb = new Database(seeded.storePath, { readonly: true });
		try {
			expect(sourceDb.query<{ idx: number }, []>("SELECT idx FROM steps ORDER BY idx").all()).toEqual([
				{ idx: 0 },
				{ idx: 1 },
				{ idx: 2 },
				{ idx: 3 },
				{ idx: 4 },
			]);
			expect(sourceDb.query<{ count: number }, []>("SELECT count(*) AS count FROM gen_metadata").get()).toEqual({
				count: 3,
			});
			expect(sourceDb.query<{ count: number }, []>("SELECT count(*) AS count FROM executor_metadata").get()).toEqual(
				{
					count: 2,
				},
			);
			expect(sourceDb.query<{ count: number }, []>("SELECT count(*) AS count FROM battle_mode_infos").get()).toEqual(
				{
					count: 1,
				},
			);
			expect(sourceDb.query<{ idx: number }, []>("SELECT idx FROM parent_references ORDER BY idx").all()).toEqual([
				{ idx: 10 },
				{ idx: 11 },
				{ idx: 12 },
			]);
			const sourceMeta = sourceDb
				.query<{ cascade_id: string; trajectory_id: string }, []>(
					"SELECT cascade_id, trajectory_id FROM trajectory_meta",
				)
				.get();
			expect(sourceMeta).toEqual({ cascade_id: sourceId, trajectory_id: seeded.trajectoryId });
			const sourceBlob = sourceDb
				.query<{ data: Uint8Array }, []>("SELECT data FROM trajectory_metadata_blob WHERE id = 'main'")
				.get();
			expect(Buffer.from(sourceBlob!.data)).toEqual(Buffer.from(originalMetadataBlob));
		} finally {
			sourceDb.close();
		}

		// Post-fork checkpoint is recorded for forkId so a second fork-of-a-fork succeeds.
		expect(inspectConversationCheckpoint(geminiDir, forkId, checkpoint, digest)).toBe("tip");

		const fork2Id = forkConversation(geminiDir, forkId, geminiDir, { checkpoint, digest });
		expect(fork2Id).toMatch(UUID_RE);
		expect(fork2Id).not.toBe(forkId);
		expect(fork2Id).not.toBe(sourceId);

		const fork2Db = new Database(conversationStorePath(geminiDir, fork2Id), { readonly: true });
		try {
			const refs = fork2Db
				.query<{ idx: number; data: Uint8Array }, []>("SELECT idx, data FROM parent_references ORDER BY idx")
				.all();
			// Kept ancestors (2) + first fork ref (1) + second fork ref (1) = 4
			expect(refs.map(r => r.idx)).toEqual([0, 1, 2, 3]);
			const secondForkFields = new Map(decodeProto(refs[3]!.data).map(f => [f.field, f]));
			expect(Buffer.from(secondForkFields.get(1)!.bytes!).toString("utf8")).toBe(forkTrajectoryId);
			expect(Number(secondForkFields.get(2)!.varint)).toBe(2);
			expect(Number(secondForkFields.get(5)!.varint)).toBe(2);
			expect(Buffer.from(secondForkFields.get(6)!.bytes!).toString("utf8")).toBe(forkId);
		} finally {
			fork2Db.close();
		}
	});
});

/** An open agy-shaped WAL store, as while agy runs. */
function liveStore(): { dir: string; id: string; file: string; db: Database } {
	const dir = makeGeminiDir();
	const id = crypto.randomUUID();
	const file = conversationStorePath(dir, id);
	fs.mkdirSync(path.dirname(file), { recursive: true });
	const db = new Database(file);
	db.run("PRAGMA journal_mode = wal");
	db.run("CREATE TABLE trajectory_meta (cascade_id TEXT, trajectory_id TEXT, trajectory_type INTEGER)");
	db.run("CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER, data TEXT)");
	db.run("INSERT INTO steps VALUES (0, 10, 'steps 0'), (1, 20, 'steps 1')");
	db.run("CREATE TABLE parent_references (idx INTEGER PRIMARY KEY, data BLOB)");
	for (const table of ["gen_metadata", "executor_metadata"]) {
		db.run(`CREATE TABLE ${table} (idx INTEGER PRIMARY KEY, data TEXT)`);
		db.run(`INSERT INTO ${table} VALUES (0, '${table} 0'), (1, '${table} 1')`);
	}
	db.run("INSERT INTO trajectory_meta VALUES (?, ?, 7)", [id, crypto.randomUUID()]);
	return { dir, id, file, db };
}

/** Close the store as agy does on exit: SQLite checkpoints and unlinks `-wal`/`-shm`. */
function exitAgy(state: { file: string; db: Database }): void {
	// Apple's system SQLite keeps the sidecars by default; agy's does not.
	state.db.fileControl(constants.SQLITE_FCNTL_PERSIST_WAL, 0);
	state.db.close();
	expect(fs.existsSync(`${state.file}-wal`)).toBe(false);
	expect(fs.existsSync(`${state.file}-shm`)).toBe(false);
}

describe("agy conversation store after agy exits", () => {
	it("records a checkpoint without the WAL sidecars", () => {
		const state = liveStore();
		exitAgy(state);

		expect(readConversationCheckpoint(state.dir, state.id, digestFor("live"))).toEqual({
			steps: 2,
			generations: 2,
			executions: 2,
		});
	});

	it("forks a checkpoint recorded while agy ran, without the WAL sidecars", () => {
		const state = liveStore();
		const digest = digestFor("live");
		const checkpoint = readConversationCheckpoint(state.dir, state.id, digest);
		exitAgy(state);

		const forkId = forkConversation(state.dir, state.id, state.dir, { checkpoint, digest });

		const fork = new Database(conversationStorePath(state.dir, forkId), { readonly: true });
		try {
			expect(fork.query("SELECT data FROM steps ORDER BY idx").all()).toEqual([
				{ data: "steps 0" },
				{ data: "steps 1" },
			]);
			expect(fork.query("SELECT cascade_id FROM trajectory_meta").get()).toEqual({ cascade_id: forkId });
		} finally {
			fork.close();
		}
	});
});

describe("agy conversation ledger", () => {
	const entry = (digest: string) => ({ digest, exactDigest: digest, role: "user" as const });

	it("keeps reading records appended after a torn one", () => {
		const state = liveStore();
		exitAgy(state);
		appendLedger(state.dir, state.id, { entries: [entry("a")] }, 0);
		// An append interrupted mid-write, then a full re-record after it.
		fs.appendFileSync(`${state.file}.ledger`, '{"at":1,"entries":[{"digest":"x"');
		appendLedger(state.dir, state.id, { entries: [entry("a"), entry("b")] }, 0);
		appendLedger(
			state.dir,
			state.id,
			{ entries: [entry("a"), entry("b"), entry("c")], pendingToolCallId: "call" },
			2,
		);

		expect(readLedger(state.dir, state.id)).toEqual({
			entries: [entry("a"), entry("b"), entry("c")],
			pendingToolCallId: "call",
		});
	});
});

describe("agy conversation sweep", () => {
	const DAY_MS = 24 * 60 * 60 * 1000;

	function store(geminiDir: string, ageMs: number, now: number): string {
		const id = crypto.randomUUID();
		const file = conversationStorePath(geminiDir, id);
		fs.mkdirSync(path.dirname(file), { recursive: true });
		new Database(file).close();
		fs.writeFileSync(`${file}.ledger`, "");
		const time = new Date(now - ageMs);
		fs.utimesSync(file, time, time);
		fs.utimesSync(`${file}.ledger`, time, time);
		return file;
	}

	it("deletes conversations idle for 14 days in every account, at most once a day", async () => {
		const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-sweep-"));
		tempDirs.push(root);
		const now = Date.now();
		const idle = store(path.join(root, "a"), 15 * DAY_MS, now);
		const recent = store(path.join(root, "b"), 13.5 * DAY_MS, now);

		await sweepConversations(root, now);
		expect(fs.existsSync(idle)).toBe(false);
		expect(fs.existsSync(`${idle}.ledger`)).toBe(false);
		expect(fs.existsSync(recent)).toBe(true);

		// Idle past 14 days by now, but the day since the last sweep has not passed.
		await sweepConversations(root, now + 0.75 * DAY_MS);
		expect(fs.existsSync(recent)).toBe(true);
	});

	it("keeps every conversation while the sweep is turned off", async () => {
		const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-sweep-"));
		tempDirs.push(root);
		const now = Date.now();
		const idle = store(path.join(root, "a"), 15 * DAY_MS, now);
		configureAgyConversationSweep(false);
		try {
			await sweepConversations(root, now);
		} finally {
			configureAgyConversationSweep(true);
		}
		expect(fs.existsSync(idle)).toBe(true);
	});
});
