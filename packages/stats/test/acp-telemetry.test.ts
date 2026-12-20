import { Database } from "bun:sqlite";
import { describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { getCompactions, getProviderDashboardStats, syncAllSessions } from "@oh-my-pi/omp-stats/aggregator";
import * as db from "@oh-my-pi/omp-stats/db";
import { getGainDashboardStats } from "@oh-my-pi/omp-stats/gain-aggregator";
import { parseSessionFile } from "@oh-my-pi/omp-stats/parser";
import {
	getOverallStats,
	getSessionRollups,
	getStatsByFolder,
	getStatsByModel,
	getStatsByProvider,
	getToolStats,
	refreshRollups,
} from "@oh-my-pi/omp-stats/rollup";
import { getConfigRootDir, getSessionsDir, getStatsDbPath } from "@oh-my-pi/pi-utils";
import { installStatsTestIsolation } from "./helpers/temp-agent";

installStatsTestIsolation("pi-stats-acp-telemetry-");

const T0 = Date.UTC(2026, 10, 15, 10, 0, 0);
const iso = (offsetMs: number) => new Date(T0 + offsetMs).toISOString();

async function writeSession(project: string, fileName: string, entries: unknown[]): Promise<string> {
	const file = path.join(getSessionsDir(), project, fileName);
	const header = {
		type: "session",
		version: 3,
		id: fileName.replace(/\.jsonl$/, ""),
		timestamp: iso(0),
		cwd: "/work/neon",
	};
	await Bun.write(file, `${[header, ...entries].map(entry => JSON.stringify(entry)).join("\n")}\n`);
	return file;
}

function acpAssistant(
	id: string,
	parentId: string | null,
	offsetMs: number,
	fields: {
		model?: string;
		stopReason?: string;
		errorMessage?: string;
		content?: unknown[];
		usage: Record<string, unknown>;
	},
) {
	return {
		type: "message",
		id,
		parentId,
		timestamp: iso(offsetMs),
		message: {
			role: "assistant",
			content: fields.content ?? [{ type: "text", text: "ok" }],
			api: "antigravity-acp",
			provider: "antigravity-cli",
			model: fields.model ?? "gemini-4-neon",
			stopReason: fields.stopReason ?? "stop",
			...(fields.errorMessage ? { errorMessage: fields.errorMessage } : {}),
			timestamp: T0 + offsetMs,
			duration: 1200,
			ttft: 240,
			usage: fields.usage,
		},
	};
}

function userMessage(id: string, parentId: string | null, offsetMs: number, text: string) {
	return {
		type: "message",
		id,
		parentId,
		timestamp: iso(offsetMs),
		message: {
			role: "user",
			content: [{ type: "text", text }],
			timestamp: T0 + offsetMs,
		},
	};
}

function toolResult(
	id: string,
	parentId: string,
	offsetMs: number,
	toolCallId: string,
	toolName: string,
	text: string,
) {
	return {
		type: "message",
		id,
		parentId,
		timestamp: iso(offsetMs),
		message: {
			role: "toolResult",
			toolCallId,
			toolName,
			content: [{ type: "text", text }],
			isError: false,
			timestamp: T0 + offsetMs,
		},
	};
}

function compactionEntry(
	id: string,
	parentId: string | null,
	offsetMs: number,
	tokensBefore: number,
	tokensAfter?: number,
	method?: string,
) {
	return {
		type: "compaction",
		id,
		parentId,
		timestamp: iso(offsetMs),
		summary: "compacted summary",
		firstKeptEntryId: parentId ?? id,
		tokensBefore,
		...(tokensAfter !== undefined ? { tokensAfter } : {}),
		...(method !== undefined ? { method } : {}),
	};
}

describe("ACP context, reasoning, zero-usage filtering, and compaction telemetry", () => {
	it("persists contextTokens and reasoningTokens on ACP turns and surfaces them in live and rolled aggregates", async () => {
		const file = await writeSession("--work--neon", "01_acp_turns.jsonl", [
			userMessage("u1", null, 1_000, "investigate cache hit rate"),
			// Intermediate parked tool-call step: no model usage yet, only occupied context from usage_update.
			acpAssistant("step-tool-1", "u1", 2_000, {
				stopReason: "toolUse",
				content: [{ type: "toolCall", id: "call_1", name: "read", arguments: { path: "src/index.ts" } }],
				usage: {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 0,
					contextTokens: 84_000,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
			}),
			toolResult("tr-1", "step-tool-1", 2_500, "call_1", "read", "file contents"),
			// Synthetic/system ACP entry with stopReason "stop" and all-zero usage must also be skipped.
			acpAssistant("step-synthetic", "tr-1", 2_800, {
				stopReason: "stop",
				usage: {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
			}),
			// Final prompt turn with billed usage, occupied context, and reasoning tokens.
			acpAssistant("turn-1", "step-synthetic", 3_000, {
				stopReason: "stop",
				usage: {
					input: 12_000,
					output: 1_500,
					cacheRead: 90_000,
					cacheWrite: 0,
					totalTokens: 103_500,
					contextTokens: 110_000,
					reasoningTokens: 900,
					cost: { input: 0.036, output: 0.0225, cacheRead: 0.0135, cacheWrite: 0, total: 0.072 },
				},
			}),
			// Detached toolUse step that carried unreported usage from a cancelled prompt, with contextTokens=0 sentinel.
			acpAssistant("turn-detached", "turn-1", 4_000, {
				stopReason: "toolUse",
				content: [{ type: "toolCall", id: "call_2", name: "grep", arguments: { pattern: "foo" } }],
				usage: {
					input: 4_000,
					output: 600,
					cacheRead: 20_000,
					cacheWrite: 0,
					totalTokens: 24_600,
					contextTokens: 0,
					reasoningTokens: 0,
					cost: { input: 0.012, output: 0.009, cacheRead: 0.003, cacheWrite: 0, total: 0.024 },
				},
			}),
			// Second billed turn with higher occupied context and reasoning tokens.
			acpAssistant("turn-2", "turn-detached", 5_000, {
				stopReason: "stop",
				usage: {
					input: 8_000,
					output: 2_000,
					cacheRead: 180_000,
					cacheWrite: 0,
					totalTokens: 190_000,
					contextTokens: 210_000,
					reasoningTokens: 1_300,
					cost: { input: 0.024, output: 0.03, cacheRead: 0.027, cacheWrite: 0, total: 0.081 },
				},
			}),
			// ACP error turn with zero tokens MUST still be recorded so error rates stay accurate.
			acpAssistant("turn-err", "turn-2", 6_000, {
				stopReason: "error",
				errorMessage: "Quota exhausted",
				usage: {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
			}),
			// Off-transcript model_usage entry with contextTokens and reasoningTokens.
			{
				type: "model_usage",
				id: "mu-1",
				parentId: "turn-err",
				timestamp: iso(7_000),
				purpose: "compaction",
				api: "antigravity-acp",
				provider: "antigravity-cli",
				model: "gemini-4-neon",
				stopReason: "stop",
				usage: {
					input: 2_000,
					output: 400,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 2_400,
					contextTokens: 40_000,
					reasoningTokens: 200,
					cost: { input: 0.006, output: 0.006, cacheRead: 0, cacheWrite: 0, total: 0.012 },
				},
			},
		]);

		await syncAllSessions({ workers: 1 });

		// Fake zero-usage tool-call and synthetic steps must NOT exist in messages.
		const recent = db.getRecentRequests(20);
		expect(recent.map(r => r.entryId).sort()).toEqual(["mu-1", "turn-1", "turn-2", "turn-detached", "turn-err"]);

		const byId = new Map(recent.map(r => [r.entryId, r]));
		expect(byId.get("turn-1")?.usage).toMatchObject({ contextTokens: 110_000, reasoningTokens: 900 });
		// contextTokens: 0 sentinel stored as NULL (omitted), reasoningTokens: 0 preserved as explicit zero.
		expect(byId.get("turn-detached")?.usage.contextTokens).toBeUndefined();
		expect(byId.get("turn-detached")?.usage.reasoningTokens).toBe(0);
		expect(byId.get("turn-2")?.usage).toMatchObject({ contextTokens: 210_000, reasoningTokens: 1_300 });
		expect(byId.get("mu-1")?.usage).toMatchObject({ contextTokens: 40_000, reasoningTokens: 200 });
		expect(byId.get("turn-err")?.stopReason).toBe("error");

		// Tool calls from skipped zero-usage parked steps are still recorded, and user reply links still resolve.
		expect(
			getToolStats()
				.map(t => t.tool)
				.sort(),
		).toEqual(["grep", "read"]);
		const userRow = db
			.currentDb()!
			.query<{ model: string | null; provider: string | null }, [string]>(
				"SELECT model, provider FROM user_messages WHERE session_file = ?",
			)
			.get(file);
		expect(userRow).toEqual({ model: "gemini-4-neon", provider: "antigravity-cli" });

		// Average context over the 3 turns with positive contextTokens: (110_000 + 210_000 + 40_000) / 3 = 120_000.
		const expectedAgg = {
			totalRequests: 5,
			failedRequests: 1,
			totalReasoningTokens: 2_400,
			avgContextTokens: 120_000,
			maxContextTokens: 210_000,
		};

		// Live (unrolled) and rolled-up aggregates must agree identically.
		expect(getOverallStats(null)).toMatchObject(expectedAgg);
		expect(getStatsByModel(null)[0]).toMatchObject({
			model: "gemini-4-neon",
			provider: "antigravity-cli",
			...expectedAgg,
		});
		expect(getStatsByFolder(null)[0]).toMatchObject({ folder: "/work/neon", ...expectedAgg });
		expect(getStatsByProvider(null)[0]).toMatchObject({
			provider: "antigravity-cli",
			totalRequests: 5,
			failedRequests: 1,
			totalReasoningTokens: 2_400,
			avgContextTokens: 120_000,
			maxContextTokens: 210_000,
		});
		expect(getSessionRollups()).toMatchObject([
			{
				sessionFile: file,
				requests: 5,
				toolCalls: 2,
				maxContextTokens: 210_000,
				totalReasoningTokens: 2_400,
				compactions: 0,
			},
		]);

		await refreshRollups();

		expect(getOverallStats(null)).toMatchObject(expectedAgg);
		expect(getStatsByModel(null)[0]).toMatchObject(expectedAgg);
		expect(getStatsByFolder(null)[0]).toMatchObject(expectedAgg);
		expect((await getProviderDashboardStats("all")).providers[0]).toMatchObject({
			provider: "antigravity-cli",
			totalReasoningTokens: 2_400,
			avgContextTokens: 120_000,
			maxContextTokens: 210_000,
		});
		expect(getSessionRollups()).toMatchObject([
			{
				sessionFile: file,
				requests: 5,
				toolCalls: 2,
				maxContextTokens: 210_000,
				totalReasoningTokens: 2_400,
				compactions: 0,
			},
		]);
	});

	it("persists ACP compaction before/after across all methods, incremental tails, and forks without altering Gain", async () => {
		const parent = await writeSession("--work--neon", "01_acp_compact.jsonl", [
			{
				type: "session_init",
				id: "init-1",
				parentId: null,
				timestamp: iso(500),
				resolvedModel: "antigravity-cli/gemini-4-neon",
			},
			acpAssistant("turn-1", "init-1", 1_000, {
				usage: {
					input: 5_000,
					output: 1_000,
					cacheRead: 390_000,
					cacheWrite: 0,
					totalTokens: 396_000,
					contextTokens: 405_000,
					reasoningTokens: 400,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
			}),
			compactionEntry("cmp-handoff", "turn-1", 2_000, 405_000, 72_000, "handoff"),
			compactionEntry("cmp-snap", "cmp-handoff", 3_000, 412_000, 140_000, "snapcompact"),
		]);
		const t1 = new Date("2026-11-15T10:05:00.000Z");
		await fs.utimes(parent, t1, t1);
		await syncAllSessions({ workers: 1 });

		// Append a soft compaction and a legacy compaction without tokensAfter in an incremental tail read.
		const tailEntries = [
			compactionEntry("cmp-soft", "cmp-snap", 4_000, 398_000, 64_000, "soft"),
			compactionEntry("cmp-legacy", "cmp-soft", 5_000, 350_000),
		];
		await fs.appendFile(parent, `${tailEntries.map(entry => JSON.stringify(entry)).join("\n")}\n`);
		const t2 = new Date("2026-11-15T10:06:00.000Z");
		await fs.utimes(parent, t2, t2);
		await syncAllSessions({ workers: 1 });

		// Fork copies the same compaction entries: fork guard must keep exactly one row per entry.
		const fullText = await Bun.file(parent).text();
		const fork = path.join(getSessionsDir(), "--work--neon", "02_acp_compact_fork.jsonl");
		await Bun.write(fork, fullText);
		await syncAllSessions({ workers: 1 });

		const acpCompactions = await getCompactions({ api: "antigravity-acp" });
		expect(acpCompactions).toHaveLength(4);
		expect(
			acpCompactions.map(c => ({
				entryId: c.entryId,
				method: c.method,
				provider: c.provider,
				model: c.model,
				api: c.api,
				tokensBefore: c.tokensBefore,
				tokensAfter: c.tokensAfter,
			})),
		).toEqual([
			{
				entryId: "cmp-legacy",
				method: null,
				provider: "antigravity-cli",
				model: "gemini-4-neon",
				api: "antigravity-acp",
				tokensBefore: 350_000,
				tokensAfter: null,
			},
			{
				entryId: "cmp-soft",
				method: "soft",
				provider: "antigravity-cli",
				model: "gemini-4-neon",
				api: "antigravity-acp",
				tokensBefore: 398_000,
				tokensAfter: 64_000,
			},
			{
				entryId: "cmp-snap",
				method: "snapcompact",
				provider: "antigravity-cli",
				model: "gemini-4-neon",
				api: "antigravity-acp",
				tokensBefore: 412_000,
				tokensAfter: 140_000,
			},
			{
				entryId: "cmp-handoff",
				method: "handoff",
				provider: "antigravity-cli",
				model: "gemini-4-neon",
				api: "antigravity-acp",
				tokensBefore: 405_000,
				tokensAfter: 72_000,
			},
		]);

		// Gain dashboard must continue counting ONLY snapcompact compactions.
		const gain = await getGainDashboardStats("all");
		expect(gain.bySource.compaction).toMatchObject({ savedTokens: 412_000 - 140_000, hits: 1 });

		// Session rollup tracks compaction count both before and after refresh.
		expect(getSessionRollups().find(s => s.sessionFile === parent)?.compactions).toBe(4);
		await refreshRollups();
		expect(getSessionRollups().find(s => s.sessionFile === parent)?.compactions).toBe(4);
	});

	it("migrates a pre-existing stats.db without new columns, purges legacy zero-usage ACP rows, and backfills via sync", async () => {
		const acpFile = await writeSession("--work--neon", "01_legacy_acp.jsonl", [
			acpAssistant("acp-tool-zero", null, 1_000, {
				stopReason: "toolUse",
				content: [{ type: "toolCall", id: "call_legacy", name: "read", arguments: { path: "README.md" } }],
				usage: {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 0,
					contextTokens: 95_000,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
			}),
			acpAssistant("acp-real", "acp-tool-zero", 2_000, {
				stopReason: "stop",
				usage: {
					input: 10_000,
					output: 1_200,
					cacheRead: 120_000,
					cacheWrite: 0,
					totalTokens: 131_200,
					contextTokens: 145_000,
					reasoningTokens: 750,
					cost: { input: 0.03, output: 0.018, cacheRead: 0.018, cacheWrite: 0, total: 0.066 },
				},
			}),
			compactionEntry("acp-cmp", "acp-real", 3_000, 145_000, 42_000, "handoff"),
		]);
		const oldNonAcpFile = await writeSession("--work--legacy", "02_old_non_acp.jsonl", [
			{
				type: "message",
				id: "old-openai",
				parentId: null,
				timestamp: "2026-06-01T10:00:00.000Z",
				message: {
					role: "assistant",
					content: [{ type: "text", text: "legacy" }],
					api: "openai-responses",
					provider: "openai",
					model: "gpt-5.4",
					stopReason: "stop",
					timestamp: Date.parse("2026-06-01T10:00:00.000Z"),
					usage: {
						input: 500,
						output: 100,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 600,
						cost: { input: 0.001, output: 0.002, cacheRead: 0, cacheWrite: 0, total: 0.003 },
					},
				},
			},
		]);
		const oldDate = new Date("2026-06-01T10:00:00.000Z");
		await fs.utimes(oldNonAcpFile, oldDate, oldDate);
		const acpStat = await fs.stat(acpFile);
		const oldStat = await fs.stat(oldNonAcpFile);

		// Plant a legacy pre-telemetry stats.db missing context_tokens, reasoning_tokens, and compactions.
		await fs.mkdir(getConfigRootDir(), { recursive: true });
		const legacy = new Database(getStatsDbPath());
		legacy.run("PRAGMA journal_mode = WAL");
		legacy.run(`
			CREATE TABLE messages (
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				session_file TEXT NOT NULL,
				entry_id TEXT NOT NULL,
				folder TEXT NOT NULL,
				model TEXT NOT NULL,
				provider TEXT NOT NULL,
				api TEXT NOT NULL,
				timestamp INTEGER NOT NULL,
				duration INTEGER,
				ttft INTEGER,
				stop_reason TEXT NOT NULL,
				error_message TEXT,
				input_tokens INTEGER NOT NULL,
				output_tokens INTEGER NOT NULL,
				cache_read_tokens INTEGER NOT NULL,
				cache_write_tokens INTEGER NOT NULL,
				total_tokens INTEGER NOT NULL,
				premium_requests REAL NOT NULL,
				aiu_nano REAL,
				cost_input REAL NOT NULL,
				cost_output REAL NOT NULL,
				cost_cache_read REAL NOT NULL,
				cost_cache_write REAL NOT NULL,
				cost_total REAL NOT NULL,
				cost_no_cache_input REAL,
				cost_unpriced INTEGER NOT NULL DEFAULT 0,
				agent_type TEXT NOT NULL DEFAULT 'main',
				service_tier TEXT,
				purpose TEXT,
				UNIQUE(session_file, entry_id)
			);
			CREATE TABLE file_offsets (
				session_file TEXT PRIMARY KEY,
				offset INTEGER NOT NULL,
				last_modified INTEGER NOT NULL,
				parser_state TEXT
			);
			CREATE TABLE meta (
				key TEXT PRIMARY KEY,
				value TEXT NOT NULL
			);
		`);
		// Mark all prior backfills complete so only the new ACP telemetry upgrade runs.
		for (const key of [
			"user_messages_v10",
			"user_message_links_v2",
			"premium_requests_priority_v2",
			"agent_type_v1",
			"fork_dedupe_v1",
			"tool_calls_v3",
			"messages_cost_reingest_v1",
			"messages_cost_unpriced_v1",
			"cost_no_cache_input_v1",
			"spotlight_v1",
			"spotlight_v3_edits",
			"spotlight_v4_needs",
			"spotlight_v5_arg_tokens",
			"spotlight_v6_toggle",
			"snapcompact_compactions_v1",
			"model_usage_purpose_v1",
			"tool_approvals_v1",
			"inherited_prefix_replay_v1",
		]) {
			legacy.query("INSERT INTO meta (key, value) VALUES (?, 'complete')").run(key);
		}
		const insertLegacyMsg = legacy.query(`
			INSERT INTO messages (
				session_file, entry_id, folder, model, provider, api, timestamp, stop_reason,
				input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, total_tokens,
				premium_requests, cost_input, cost_output, cost_cache_read, cost_cache_write, cost_total
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?)
		`);
		// Pre-existing fake zero-usage ACP tool step + real ACP turn + old non-ACP turn.
		insertLegacyMsg.run(
			acpFile,
			"acp-tool-zero",
			"/work/neon",
			"gemini-4-neon",
			"antigravity-cli",
			"antigravity-acp",
			T0 + 1_000,
			"toolUse",
			0,
			0,
			0,
			0,
			0,
			0,
			0,
			0,
			0,
			0,
		);
		insertLegacyMsg.run(
			acpFile,
			"acp-real",
			"/work/neon",
			"gemini-4-neon",
			"antigravity-cli",
			"antigravity-acp",
			T0 + 2_000,
			"stop",
			10_000,
			1_200,
			120_000,
			0,
			131_200,
			0.03,
			0.018,
			0.018,
			0,
			0.066,
		);
		insertLegacyMsg.run(
			oldNonAcpFile,
			"old-openai",
			"/work/legacy",
			"gpt-5.4",
			"openai",
			"openai-responses",
			oldDate.getTime(),
			"stop",
			500,
			100,
			0,
			0,
			600,
			0.001,
			0.002,
			0,
			0,
			0.003,
		);
		const insertOffset = legacy.query(
			"INSERT INTO file_offsets (session_file, offset, last_modified, parser_state) VALUES (?, ?, ?, NULL)",
		);
		insertOffset.run(acpFile, acpStat.size, acpStat.mtimeMs);
		insertOffset.run(oldNonAcpFile, oldStat.size, oldStat.mtimeMs);
		legacy.close();

		// Opening the DB migrates columns, creates compactions, purges fake zero-usage ACP rows, and drops ACP cursor.
		const migrated = await db.initDb();
		const cols = migrated
			.query<{ name: string }, []>("PRAGMA table_info(messages)")
			.all()
			.map(c => c.name);
		expect(cols).toContain("context_tokens");
		expect(cols).toContain("reasoning_tokens");
		expect(
			db
				.getRecentRequests(10)
				.map(r => r.entryId)
				.sort(),
		).toEqual(["acp-real", "old-openai"]);
		expect(db.getFileOffset(acpFile)).toBeNull();
		expect(db.getFileOffset(oldNonAcpFile)).not.toBeNull();

		// Next sync cleanly backfills context_tokens, reasoning_tokens, and compactions for the ACP session.
		await syncAllSessions({ workers: 1 });
		const acpRow = db.getRecentRequests(10).find(r => r.entryId === "acp-real");
		expect(acpRow?.usage).toMatchObject({ contextTokens: 145_000, reasoningTokens: 750 });
		expect(await getCompactions({ api: "antigravity-acp" })).toMatchObject([
			{ entryId: "acp-cmp", method: "handoff", tokensBefore: 145_000, tokensAfter: 42_000 },
		]);
		// Old non-ACP row stays intact with null context/reasoning telemetry.
		const oldRow = db.getRecentRequests(10).find(r => r.entryId === "old-openai");
		expect(oldRow?.usage.contextTokens).toBeUndefined();
		expect(oldRow?.usage.reasoningTokens).toBeUndefined();
		const byProvider = new Map(getStatsByProvider(null).map(p => [p.provider, p]));
		expect(byProvider.get("openai")).toMatchObject({
			totalRequests: 1,
			totalReasoningTokens: null,
			avgContextTokens: null,
			maxContextTokens: null,
		});
		expect(byProvider.get("antigravity-cli")).toMatchObject({
			totalRequests: 1,
			totalReasoningTokens: 750,
			avgContextTokens: 145_000,
			maxContextTokens: 145_000,
		});
	});

	it("preserves non-ACP provider stats including zero-token entries and optional reasoning tokens", async () => {
		const file = await writeSession("--work--non-acp", "01_non_acp.jsonl", [
			{
				type: "message",
				id: "non-acp-zero",
				parentId: null,
				timestamp: iso(1_000),
				message: {
					role: "assistant",
					content: [{ type: "text", text: "" }],
					api: "openai-responses",
					provider: "openai",
					model: "gpt-5.4",
					stopReason: "stop",
					timestamp: T0 + 1_000,
					usage: {
						input: 0,
						output: 0,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 0,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
				},
			},
			{
				type: "message",
				id: "non-acp-reasoning",
				parentId: "non-acp-zero",
				timestamp: iso(2_000),
				message: {
					role: "assistant",
					content: [{ type: "text", text: "done" }],
					api: "openai-responses",
					provider: "openai",
					model: "gpt-5.4",
					stopReason: "stop",
					timestamp: T0 + 2_000,
					usage: {
						input: 1_000,
						output: 500,
						cacheRead: 400,
						cacheWrite: 0,
						totalTokens: 1_900,
						reasoningTokens: 320,
						cost: { input: 0.002, output: 0.005, cacheRead: 0.0002, cacheWrite: 0, total: 0.0072 },
					},
				},
			},
		]);

		const parsed = await parseSessionFile(file);
		expect(parsed.stats.map(s => s.entryId)).toEqual(["non-acp-zero", "non-acp-reasoning"]);

		await syncAllSessions({ workers: 1 });
		await refreshRollups();
		expect(getOverallStats(null)).toMatchObject({
			totalRequests: 2,
			totalReasoningTokens: 320,
			avgContextTokens: null,
			maxContextTokens: null,
		});
	});

	it("skips non-object JSON lines in transcripts without crashing replay", async () => {
		const dir = path.join(getSessionsDir(), "--proj-non-object--");
		await fs.mkdir(dir, { recursive: true });
		const file = path.join(dir, "2026-12-19T00-00-00-000Z_non-object.jsonl");
		const lines = [
			JSON.stringify({ type: "session", id: "sess-non-obj", timestamp: iso(0) }),
			'"stray-string"',
			"42",
			"true",
			"null",
			"[1, 2, 3]",
			JSON.stringify({
				type: "message",
				id: "acp-after-junk",
				timestamp: iso(1_000),
				message: {
					role: "assistant",
					content: [{ type: "text", text: "ok" }],
					api: "antigravity-acp",
					provider: "antigravity-cli",
					model: "gemini-4-neon",
					stopReason: "stop",
					timestamp: T0 + 1_000,
					usage: {
						input: 1_000,
						output: 200,
						cacheRead: 4_000,
						cacheWrite: 0,
						totalTokens: 5_200,
						contextTokens: 5_200,
						reasoningTokens: 80,
						cost: { input: 0.003, output: 0.003, cacheRead: 0.0006, cacheWrite: 0, total: 0.0066 },
					},
				},
			}),
		];
		await Bun.write(file, `${lines.join("\n")}\n`);

		const parsed = await parseSessionFile(file);
		expect(parsed.stats.map(s => s.entryId)).toEqual(["acp-after-junk"]);
		expect(parsed.stats[0]?.usage.contextTokens).toBe(5_200);
		expect(parsed.stats[0]?.usage.reasoningTokens).toBe(80);
	});
});
