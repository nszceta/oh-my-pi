import { Database } from "bun:sqlite";
import { describe, expect, it } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { isContextOverflow } from "@oh-my-pi/pi-ai/error";
import { antigravityCliCanReuseLiveSession } from "@oh-my-pi/pi-ai/providers/antigravity-cli";
import {
	conversationStorePath,
	readConversationCheckpoint,
} from "@oh-my-pi/pi-ai/providers/antigravity-cli/conversation-store";
import {
	AgyHost,
	type AgyConnection,
	type AgyStepOptions,
	type AgyTransport,
	type AgyTransportOptions,
} from "@oh-my-pi/pi-ai/providers/antigravity-cli/host";
import {
	AGY_TOOL_RESULT_TEXT_BUDGETS,
	maxReplayBytes,
	transcriptDigest,
} from "@oh-my-pi/pi-ai/providers/antigravity-cli/reconcile";
import { StepWriter } from "@oh-my-pi/pi-ai/providers/antigravity-cli/step-writer";
import { AssistantMessageEventStream } from "@oh-my-pi/pi-ai/utils/event-stream";
import { McpBridge, type McpToolOutput } from "@oh-my-pi/pi-ai/providers/antigravity-cli/mcp-bridge";
import type { Context, Message, Model, ToolResultMessage, UserMessage } from "@oh-my-pi/pi-ai/types";
import type { ContentBlock, PromptResponse, SessionConfigOption, Usage as AgyUsage } from "@oh-my-pi/pi-utils/acp";
import { assistantMessage, testModel, toolResultMessage } from "./helpers/uai2";

interface FakeTimer {
	delayMs: number;
	callback(): void;
	cancelled: boolean;
	cancel(): void;
}

class FakeTransport implements AgyTransport {
	readonly connection: AgyConnection;
	readonly exited: Promise<number>;
	closed = false;

	constructor(connection: AgyConnection) {
		this.connection = connection;
		this.exited = new Promise<number>(() => undefined);
	}

	close(): void {
		this.closed = true;
	}
}

class Harness {
	readonly model: Model<"antigravity-acp"> = testModel("antigravity-acp", "antigravity-cli", "agy-test");
	readonly timers: FakeTimer[] = [];
	readonly transports: FakeTransport[] = [];
	readonly loadSessions: string[] = [];
	readonly sessions: string[] = [];
	readonly geminiDir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-host-test-"));

	schedule = (delayMs: number, callback: () => void): FakeTimer => {
		const timer: FakeTimer = { delayMs, callback, cancelled: false, cancel: () => (timer.cancelled = true) };
		this.timers.push(timer);
		return timer;
	};

	/** A connection whose first prompt emits text, then ends the turn. */
	startTransport = (options: AgyTransportOptions): Promise<AgyTransport> => {
		const controller = new AbortController();
		const connection = {
			signal: controller.signal,
			initialize: async () => ({}),
			newSession: async () => {
				const sessionId = crypto.randomUUID();
				this.sessions.push(sessionId);
				return { sessionId, configOptions: [] };
			},
			loadSession: async (params: { sessionId: string }) => {
				this.loadSessions.push(params.sessionId);
				return { configOptions: [] };
			},
			closeSession: async () => ({}),
			setSessionConfigOption: async () => ({ configOptions: [] }),
			prompt: async (params: { sessionId: string }) => {
				this.emitText(options, params.sessionId, "ok");
				return { stopReason: "end_turn" };
			},
			cancel: async () => ({}),
		} as unknown as AgyConnection;
		const transport = new FakeTransport(connection);
		this.transports.push(transport);
		return Promise.resolve(transport);
	};

	emitText(options: AgyTransportOptions, sessionId: string, text: string): void {
		options.onUpdate({
			sessionId,
			update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text } },
		});
	}

	writer(): StepWriter {
		return new StepWriter(this.model, new AssistantMessageEventStream());
	}

	step(
		messages: readonly Message[],
		host: AgyHost,
		tools?: Context["tools"],
		options: Omit<AgyStepOptions, "geminiDir"> = {},
		model: Model<"antigravity-acp"> = this.model,
	): Promise<StepWriter> {
		const context = { messages, ...(tools ? { tools } : {}) } as Context;
		const writer = new StepWriter(model, new AssistantMessageEventStream());
		return host.step(model, context, { geminiDir: this.geminiDir, ...options }, writer).then(() => writer);
	}

	armedIdleStop(idleStopMs: number): FakeTimer | undefined {
		return this.timers.find(timer => timer.delayMs === idleStopMs && !timer.cancelled);
	}
}

function user(text: string): UserMessage {
	return { role: "user", content: text, timestamp: 0 };
}

const READ_TOOL = {
	name: "read",
	description: "Read a file",
	parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
};

function readResult(writer: StepWriter, text: string): ToolResultMessage {
	const call = writer.output.content.find(block => block.type === "toolCall");
	if (call?.type !== "toolCall") throw new Error("step emitted no tool call");
	return {
		role: "toolResult",
		toolCallId: call.id,
		toolName: call.name,
		content: [{ type: "text", text }],
		isError: false,
		timestamp: 0,
	};
}

it("prices a turn's reported usage at the model's list rates", () => {
	const model = testModel("antigravity-acp", "antigravity-cli", "gemini-4-neon", {
		cost: { input: 3, output: 15, cacheRead: 0.15, cacheWrite: 0 },
	});
	const writer = new StepWriter(model, new AssistantMessageEventStream());
	writer.usage(32_148, { inputTokens: 21_851, outputTokens: 297, cachedReadTokens: 10_000, totalTokens: 32_148 });
	const { cost } = writer.output.usage;
	expect(cost.input).toBeCloseTo(0.065553, 9);
	expect(cost.output).toBeCloseTo(0.004455, 9);
	expect(cost.cacheRead).toBeCloseTo(0.0015, 9);
	expect(cost.total).toBeCloseTo(0.071508, 9);
});

describe("AgyHost idle stop", () => {
	it("stops the transport on the idle timer and reloads the same conversation on the next turn", async () => {
		const harness = new Harness();
		const idleStopMs = 1_000;
		const host = new AgyHost({
			idleStopMs,
			schedule: harness.schedule,
			startTransport: harness.startTransport,
		});
		const messages = [user("first")];
		const first = await harness.step(messages, host);

		expect(host.conversationId).toBe(harness.sessions[0]);
		expect(harness.transports[0].closed).toBe(false);
		const idle = harness.armedIdleStop(idleStopMs);
		expect(idle).toBeDefined();

		idle!.callback();
		expect(harness.transports[0].closed).toBe(true);

		const next = user("second");
		await harness.step([...messages, first.output, next], host);
		expect(harness.transports.length).toBe(2);
		expect(harness.transports[1].closed).toBe(false);
		expect(harness.loadSessions).toEqual([harness.sessions[0]]);
		expect(host.conversationId).toBe(harness.sessions[0]);
	});

	it("does not arm the idle timer while a tool call is parked", async () => {
		const harness = new Harness();
		const idleStopMs = 1_000;
		const host = new AgyHost({
			idleStopMs,
			schedule: harness.schedule,
			startTransport: options => {
				const controller = new AbortController();
				const connection = {
					signal: controller.signal,
					initialize: async () => ({}),
					newSession: async () => {
						const sessionId = crypto.randomUUID();
						harness.sessions.push(sessionId);
						return { sessionId, configOptions: [] };
					},
					loadSession: async (params: { sessionId: string }) => {
						harness.loadSessions.push(params.sessionId);
						return { configOptions: [] };
					},
					closeSession: async () => ({}),
					setSessionConfigOption: async () => ({ configOptions: [] }),
					prompt: async (params: { sessionId: string }) => {
						harness.emitText(options, params.sessionId, "reading");
						options.onUpdate({
							sessionId: params.sessionId,
							update: { sessionUpdate: "tool_call", toolCallId: "t1", title: "mcp_ide-tools_read" },
						});
						// Park the host at the unresolved tool call; the result never arrives.
						await options.onCall("read", { path: "foo" }, params.sessionId);
						return { stopReason: "end_turn" };
					},
					cancel: async () => ({}),
				} as unknown as AgyConnection;
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});
		const read = {
			name: "read",
			description: "Read a file",
			parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
		};
		await harness.step([user("read the file")], host, [read]);

		expect(harness.transports[0].closed).toBe(false);
		expect(harness.armedIdleStop(idleStopMs)).toBeUndefined();
	});
});

function configOptionsFor(modelId: string, currentThoughtLevel: string): SessionConfigOption[] {
	return [
		{
			id: "model",
			name: "Model",
			type: "select",
			currentValue: modelId,
			options: [{ value: modelId, name: modelId }],
		},
		{
			id: "thought_level",
			name: "Thought Level",
			type: "select",
			currentValue: currentThoughtLevel,
			options: [
				{ value: "minimal", name: "Minimal" },
				{ value: "medium", name: "Medium" },
				{ value: "high", name: "High" },
			],
		},
	];
}

async function expectAsyncContextOverflow(promise: Promise<unknown>): Promise<Error> {
	let caught: unknown;
	try {
		await promise;
	} catch (error) {
		caught = error;
	}
	expect(caught).toBeInstanceOf(Error);
	const err = caught as Error;
	expect(isContextOverflow({ stopReason: "error", errorMessage: err.message })).toBe(true);
	return err;
}

describe("AgyHost chunked replay and context overflow", () => {
	it("keeps the requested thought_level across multi-chunk fresh replay, hides seed output, rejects seed tool calls, and emits only the final turn", async () => {
		const harness = new Harness();
		const chunkBytes = 1_600;
		let activeThoughtLevel = "medium";
		const thoughtLevelChanges: string[] = [];
		const promptRecords: { thoughtLevel: string; prompt: ContentBlock[] }[] = [];
		const seedToolOutputs: { isError?: boolean; text: string }[] = [];

		const host = new AgyHost({
			chunkBytes,
			schedule: harness.schedule,
			startTransport: options => {
				const controller = new AbortController();
				const connection = {
					signal: controller.signal,
					initialize: async () => ({}),
					newSession: async () => {
						const sessionId = crypto.randomUUID();
						harness.sessions.push(sessionId);
						return { sessionId, configOptions: configOptionsFor(harness.model.id, activeThoughtLevel) };
					},
					loadSession: async () => ({ configOptions: configOptionsFor(harness.model.id, activeThoughtLevel) }),
					closeSession: async () => ({}),
					setSessionConfigOption: async (params: { configId: string; value: string }) => {
						if (params.configId === "thought_level") {
							activeThoughtLevel = params.value;
							thoughtLevelChanges.push(params.value);
						}
						return { configOptions: configOptionsFor(harness.model.id, activeThoughtLevel) };
					},
					prompt: async (params: { sessionId: string; prompt: ContentBlock[] }) => {
						promptRecords.push({ thoughtLevel: activeThoughtLevel, prompt: params.prompt });
						const header = params.prompt[0]?.type === "text" ? params.prompt[0].text : "";
						const isSeed = header.includes('Reply only with "OK"');
						if (isSeed) {
							options.onUpdate({
								sessionId: params.sessionId,
								update: {
									sessionUpdate: "agent_thought_chunk",
									content: { type: "text", text: "seed thinking should stay hidden" },
								},
							});
							harness.emitText(options, params.sessionId, "OK seed text should stay hidden");
							options.onUpdate({
								sessionId: params.sessionId,
								update: { sessionUpdate: "tool_call", toolCallId: "seed_t1", title: "mcp_ide-tools_read_file" },
							});
							const output = await options.onCall(
								"read_file",
								{ AbsolutePath: "/repo/foo.ts" },
								params.sessionId,
							);
							seedToolOutputs.push({
								isError: output.isError,
								text: output.content.map(c => (c.type === "text" ? c.text : "")).join(""),
							});
							return { stopReason: "end_turn" };
						}
						options.onUpdate({
							sessionId: params.sessionId,
							update: {
								sessionUpdate: "agent_thought_chunk",
								content: { type: "text", text: "final thinking" },
							},
						});
						harness.emitText(options, params.sessionId, "final answer");
						return { stopReason: "end_turn" };
					},
					cancel: async () => ({}),
				} as unknown as AgyConnection;
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});

		const readTool = {
			name: "read",
			description: "Read a file",
			parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
		};
		const messages: Message[] = [
			user("inspect repo"),
			assistantMessage([{ type: "toolCall", id: "agy_1", name: "read", arguments: { path: "big.ts" } }]),
			toolResultMessage("agy_1", "data-".repeat(900)),
			assistantMessage([{ type: "text", text: "done reading" }], { stopReason: "stop" }),
			user("summarize now"),
		];

		const writer = await harness.step(messages, host, [readTool], { reasoning: "high" });

		expect(promptRecords.length).toBeGreaterThan(2);
		for (const record of promptRecords) {
			expect(record.thoughtLevel).toBe("high");
		}
		expect(thoughtLevelChanges).toEqual(["high"]);

		expect(seedToolOutputs.length).toBe(promptRecords.length - 1);
		for (const rejected of seedToolOutputs) {
			expect(rejected.isError).toBe(true);
			expect(rejected.text).toContain("history is still loading");
		}

		expect(host.hasPendingTurn).toBe(false);
		expect(writer.output.content).toEqual([
			expect.objectContaining({ type: "thinking", thinking: "final thinking" }),
			{ type: "text", text: "final answer" },
		]);
	});

	it("rejects fresh replay upfront with a context-overflow error without creating a session when exceeding maxReplayBytes", async () => {
		const harness = new Harness();
		const smallModel = testModel("antigravity-acp", "antigravity-cli", "agy-small", { contextWindow: 10_000 });
		const budget = maxReplayBytes(smallModel.contextWindow)!;
		let newSessionCalls = 0;
		let promptCalls = 0;

		const host = new AgyHost({
			schedule: harness.schedule,
			startTransport: () => {
				const controller = new AbortController();
				const connection = {
					signal: controller.signal,
					initialize: async () => ({}),
					newSession: async () => {
						newSessionCalls++;
						return { sessionId: crypto.randomUUID(), configOptions: [] };
					},
					loadSession: async () => ({ configOptions: [] }),
					closeSession: async () => ({}),
					setSessionConfigOption: async () => ({ configOptions: [] }),
					prompt: async () => {
						promptCalls++;
						return { stopReason: "end_turn" };
					},
					cancel: async () => ({}),
				} as unknown as AgyConnection;
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});

		const messages: Message[] = [
			user("start"),
			assistantMessage([{ type: "text", text: "x".repeat(budget + 1_024) }], { stopReason: "stop" }),
			user("continue"),
		];

		await expectAsyncContextOverflow(harness.step(messages, host, undefined, {}, smallModel));
		expect(newSessionCalls).toBe(0);
		expect(promptCalls).toBe(0);
	});

	it("maps a seed-turn maxMessageTokens notice to context overflow and stops before subsequent prompts", async () => {
		const harness = new Harness();
		let promptCalls = 0;

		const host = new AgyHost({
			chunkBytes: 1_600,
			schedule: harness.schedule,
			startTransport: options => {
				const controller = new AbortController();
				const connection = {
					signal: controller.signal,
					initialize: async () => ({}),
					newSession: async () => {
						const sessionId = crypto.randomUUID();
						harness.sessions.push(sessionId);
						return { sessionId, configOptions: configOptionsFor(harness.model.id, "medium") };
					},
					loadSession: async () => ({ configOptions: [] }),
					closeSession: async () => ({}),
					setSessionConfigOption: async () => ({ configOptions: [] }),
					prompt: async (params: { sessionId: string }) => {
						promptCalls++;
						harness.emitText(options, params.sessionId, "⚠ API error: maxMessageTokens must be positive");
						return { stopReason: "end_turn" };
					},
					cancel: async () => ({}),
				} as unknown as AgyConnection;
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});

		const messages: Message[] = [
			user("start"),
			assistantMessage([{ type: "text", text: "y".repeat(4_000) }], { stopReason: "stop" }),
			user("continue"),
		];

		await expectAsyncContextOverflow(harness.step(messages, host));
		expect(promptCalls).toBe(1);
	});

	it("maps a normal-turn maxMessageTokens notice to context overflow", async () => {
		const harness = new Harness();
		let promptCalls = 0;

		const host = new AgyHost({
			schedule: harness.schedule,
			startTransport: options => {
				const controller = new AbortController();
				const connection = {
					signal: controller.signal,
					initialize: async () => ({}),
					newSession: async () => {
						const sessionId = crypto.randomUUID();
						harness.sessions.push(sessionId);
						return { sessionId, configOptions: [] };
					},
					loadSession: async () => ({ configOptions: [] }),
					closeSession: async () => ({}),
					setSessionConfigOption: async () => ({ configOptions: [] }),
					prompt: async (params: { sessionId: string }) => {
						promptCalls++;
						harness.emitText(options, params.sessionId, "⚠ maxMessageTokens must be positive");
						return { stopReason: "end_turn" };
					},
					cancel: async () => ({}),
				} as unknown as AgyConnection;
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});

		await expectAsyncContextOverflow(harness.step([user("hello")], host));
		expect(promptCalls).toBe(1);
	});
});

function seedRestoreSource(
	geminiDir: string,
	modelId: string,
	ownerSessionId?: string,
): { sourceId: string; storePath: string; messages: Message[] } {
	const sourceId = crypto.randomUUID();
	const storePath = conversationStorePath(geminiDir, sourceId);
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
			sourceId,
			crypto.randomUUID(),
			1,
		]);
		db.run("INSERT INTO steps (idx, step_type, data) VALUES (0, 10, ?), (1, 20, ?)", [
			Buffer.from("step-0"),
			Buffer.from("step-1"),
		]);
		db.run("INSERT INTO gen_metadata (idx, data) VALUES (0, ?)", [Buffer.from("gen-0")]);
		db.run("INSERT INTO executor_metadata (idx, data) VALUES (0, ?)", [Buffer.from("exec-0")]);
	} finally {
		db.close();
	}

	const firstUser = user("first");
	const firstAssistantBase = assistantMessage([{ type: "text", text: "first reply" }], {
		api: "antigravity-acp",
		provider: "antigravity-cli",
		model: modelId,
		stopReason: "stop",
	});
	const digest = transcriptDigest([firstUser, firstAssistantBase]);
	const checkpoint = readConversationCheckpoint(geminiDir, sourceId, digest, ownerSessionId);
	const firstAssistant = {
		...firstAssistantBase,
		providerPayload: {
			type: "antigravityCli" as const,
			conversationId: sourceId,
			digest,
			checkpoint,
		},
	};
	return { sourceId, storePath, messages: [firstUser, firstAssistant, user("second")] };
}

describe("AgyHost restore forking", () => {
	it("uses native unstable_forkSession on tip restore when sessionCapabilities.fork is advertised", async () => {
		const harness = new Harness();
		try {
			const { sourceId, messages } = seedRestoreSource(harness.geminiDir, harness.model.id);
			const nativeForkId = crypto.randomUUID();
			const forkCalls: { sessionId: string; cwd: string; mcpServers: unknown[]; _meta?: unknown }[] = [];
			const promptSessions: string[] = [];

			const host = new AgyHost({
				schedule: harness.schedule,
				startTransport: options => {
					const controller = new AbortController();
					const connection = {
						signal: controller.signal,
						initialize: async () => ({
							agentCapabilities: { sessionCapabilities: { fork: {} } },
						}),
						newSession: async () => {
							const sessionId = crypto.randomUUID();
							harness.sessions.push(sessionId);
							return { sessionId, configOptions: [] };
						},
						loadSession: async (params: { sessionId: string }) => {
							harness.loadSessions.push(params.sessionId);
							return { configOptions: [] };
						},
						unstable_forkSession: async (params: {
							sessionId: string;
							cwd: string;
							mcpServers: unknown[];
							_meta?: unknown;
						}) => {
							forkCalls.push(params);
							return { sessionId: nativeForkId, configOptions: [] };
						},
						closeSession: async () => ({}),
						setSessionConfigOption: async () => ({ configOptions: [] }),
						prompt: async (params: { sessionId: string }) => {
							promptSessions.push(params.sessionId);
							harness.emitText(options, params.sessionId, "forked reply");
							return { stopReason: "end_turn" };
						},
						cancel: async () => ({}),
					} as unknown as AgyConnection;
					const transport = new FakeTransport(connection);
					harness.transports.push(transport);
					return Promise.resolve(transport);
				},
			});

			const writer = await harness.step(messages, host, undefined, { cwd: "/tmp/work" });

			expect(forkCalls).toHaveLength(1);
			expect(forkCalls[0]!.sessionId).toBe(sourceId);
			expect(forkCalls[0]!.cwd).toBe("/tmp/work");
			expect(forkCalls[0]!.mcpServers).toEqual([]);
			expect(forkCalls[0]!._meta).toBeDefined();
			expect(harness.loadSessions).toEqual([]);
			expect(harness.sessions).toEqual([]);
			expect(promptSessions).toEqual([nativeForkId]);
			expect(host.conversationId).toBe(nativeForkId);
			expect(writer.output.content).toEqual([{ type: "text", text: "forked reply" }]);

			// Host must not have created a copied SQLite DB on disk itself.
			const dbFiles = fs
				.readdirSync(path.join(harness.geminiDir, "antigravity-cli", "conversations"))
				.filter(name => name.endsWith(".db"));
			expect(dbFiles).toEqual([`${sourceId}.db`]);
		} finally {
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("uses SQLite forkConversation + loadSession on rewind restore even when sessionCapabilities.fork is advertised", async () => {
		const harness = new Harness();
		try {
			const { sourceId, storePath, messages } = seedRestoreSource(harness.geminiDir, harness.model.id);

			// Advance source DB past the recorded checkpoint so restore is a rewind.
			const db = new Database(storePath);
			try {
				db.run("INSERT INTO steps (idx, step_type, data) VALUES (2, 30, ?)", [Buffer.from("step-2")]);
			} finally {
				db.close();
			}

			const forkCalls: unknown[] = [];
			const promptSessions: string[] = [];

			const host = new AgyHost({
				schedule: harness.schedule,
				startTransport: options => {
					const controller = new AbortController();
					const connection = {
						signal: controller.signal,
						initialize: async () => ({
							agentCapabilities: { sessionCapabilities: { fork: {} } },
						}),
						newSession: async () => {
							const sessionId = crypto.randomUUID();
							harness.sessions.push(sessionId);
							return { sessionId, configOptions: [] };
						},
						loadSession: async (params: { sessionId: string }) => {
							harness.loadSessions.push(params.sessionId);
							return { configOptions: [] };
						},
						unstable_forkSession: async (params: unknown) => {
							forkCalls.push(params);
							return { sessionId: crypto.randomUUID(), configOptions: [] };
						},
						closeSession: async () => ({}),
						setSessionConfigOption: async () => ({ configOptions: [] }),
						prompt: async (params: { sessionId: string }) => {
							promptSessions.push(params.sessionId);
							harness.emitText(options, params.sessionId, "rewound reply");
							return { stopReason: "end_turn" };
						},
						cancel: async () => ({}),
					} as unknown as AgyConnection;
					const transport = new FakeTransport(connection);
					harness.transports.push(transport);
					return Promise.resolve(transport);
				},
			});

			await harness.step(messages, host);

			expect(forkCalls).toEqual([]);
			expect(harness.loadSessions).toHaveLength(1);
			const copiedForkId = harness.loadSessions[0]!;
			expect(copiedForkId).not.toBe(sourceId);
			expect(fs.existsSync(conversationStorePath(harness.geminiDir, copiedForkId))).toBe(true);
			expect(promptSessions).toEqual([copiedForkId]);
			expect(host.conversationId).toBe(copiedForkId);
		} finally {
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("falls back to SQLite forkConversation + loadSession on tip restore when sessionCapabilities.fork is absent", async () => {
		const harness = new Harness();
		try {
			const { sourceId, messages } = seedRestoreSource(harness.geminiDir, harness.model.id);
			const forkCalls: unknown[] = [];
			const promptSessions: string[] = [];

			const host = new AgyHost({
				schedule: harness.schedule,
				startTransport: options => {
					const controller = new AbortController();
					const connection = {
						signal: controller.signal,
						initialize: async () => ({
							agentCapabilities: { sessionCapabilities: {} },
						}),
						newSession: async () => {
							const sessionId = crypto.randomUUID();
							harness.sessions.push(sessionId);
							return { sessionId, configOptions: [] };
						},
						loadSession: async (params: { sessionId: string }) => {
							harness.loadSessions.push(params.sessionId);
							return { configOptions: [] };
						},
						unstable_forkSession: async (params: unknown) => {
							forkCalls.push(params);
							return { sessionId: crypto.randomUUID(), configOptions: [] };
						},
						closeSession: async () => ({}),
						setSessionConfigOption: async () => ({ configOptions: [] }),
						prompt: async (params: { sessionId: string }) => {
							promptSessions.push(params.sessionId);
							harness.emitText(options, params.sessionId, "fallback reply");
							return { stopReason: "end_turn" };
						},
						cancel: async () => ({}),
					} as unknown as AgyConnection;
					const transport = new FakeTransport(connection);
					harness.transports.push(transport);
					return Promise.resolve(transport);
				},
			});

			await harness.step(messages, host);

			expect(forkCalls).toEqual([]);
			expect(harness.loadSessions).toHaveLength(1);
			const copiedForkId = harness.loadSessions[0]!;
			expect(copiedForkId).not.toBe(sourceId);
			expect(fs.existsSync(conversationStorePath(harness.geminiDir, copiedForkId))).toBe(true);
			expect(promptSessions).toEqual([copiedForkId]);
			expect(host.conversationId).toBe(copiedForkId);
		} finally {
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("truncates an owned rewind with an uncommitted tail in place and reloads the same cascade_id", async () => {
		const harness = new Harness();
		try {
			const events: string[] = [];
			const forkCalls: unknown[] = [];
			const promptSessions: string[] = [];
			let turnNumber = 0;

			function initStore(sessionId: string): string {
				const storePath = conversationStorePath(harness.geminiDir, sessionId);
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
						CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, data BLOB NOT NULL);
						CREATE TABLE parent_references (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);
						CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);
						CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);
					`);
					db.run("INSERT INTO trajectory_meta (cascade_id, trajectory_id, trajectory_type) VALUES (?, ?, ?)", [
						sessionId,
						crypto.randomUUID(),
						1,
					]);
					db.run("INSERT INTO steps (idx, step_type, data) VALUES (0, 10, ?), (1, 20, ?)", [
						Buffer.from("step-0"),
						Buffer.from("step-1"),
					]);
					db.run("INSERT INTO gen_metadata (idx, data) VALUES (0, ?)", [Buffer.from("gen-0")]);
					db.run("INSERT INTO executor_metadata (idx, data) VALUES (0, ?)", [Buffer.from("exec-0")]);
				} finally {
					db.close();
				}
				return storePath;
			}

			let abortPromptCancelled = Promise.withResolvers<void>();
			const abortPromptStarted = Promise.withResolvers<void>();
			const host = new AgyHost({
				schedule: harness.schedule,
				startTransport: options => {
					const controller = new AbortController();
					const connection = {
						signal: controller.signal,
						initialize: async () => ({
							agentCapabilities: { sessionCapabilities: { fork: {} } },
						}),
						newSession: async () => {
							const sessionId = crypto.randomUUID();
							harness.sessions.push(sessionId);
							initStore(sessionId);
							events.push(`new:${sessionId}`);
							return { sessionId, configOptions: [] };
						},
						loadSession: async (params: { sessionId: string }) => {
							harness.loadSessions.push(params.sessionId);
							events.push(`load:${params.sessionId}`);
							// Verify trailing uncommitted rows are already gone before agy loads the store.
							const check = new Database(conversationStorePath(harness.geminiDir, params.sessionId), {
								readonly: true,
							});
							try {
								expect(check.query("SELECT idx FROM steps ORDER BY idx").all()).toEqual([
									{ idx: 0 },
									{ idx: 1 },
								]);
							} finally {
								check.close();
							}
							return { configOptions: [] };
						},
						closeSession: async (params: { sessionId: string }) => {
							events.push(`close:${params.sessionId}`);
							return {};
						},
						unstable_forkSession: async (params: unknown) => {
							forkCalls.push(params);
							return { sessionId: crypto.randomUUID(), configOptions: [] };
						},
						setSessionConfigOption: async () => ({ configOptions: [] }),
						prompt: async (params: { sessionId: string }) => {
							turnNumber++;
							promptSessions.push(params.sessionId);
							if (turnNumber === 1) {
								harness.emitText(options, params.sessionId, "turn 1 reply");
								return { stopReason: "end_turn" };
							}
							if (turnNumber === 2) {
								// Simulate uncommitted rows written by agy before user aborts the turn.
								const db = new Database(conversationStorePath(harness.geminiDir, params.sessionId));
								try {
									db.run("INSERT INTO steps (idx, step_type, data) VALUES (2, 30, ?)", [
										Buffer.from("aborted-step-2"),
									]);
									db.run("INSERT INTO gen_metadata (idx, data) VALUES (1, ?)", [Buffer.from("aborted-gen-1")]);
									db.run("INSERT INTO executor_metadata (idx, data) VALUES (1, ?)", [
										Buffer.from("aborted-exec-1"),
									]);
								} finally {
									db.close();
								}
								abortPromptStarted.resolve();
								await abortPromptCancelled.promise;
								return { stopReason: "cancelled" };
							}
							harness.emitText(options, params.sessionId, "retried reply");
							return { stopReason: "end_turn" };
						},
						cancel: async () => {
							abortPromptCancelled.resolve();
							abortPromptCancelled = Promise.withResolvers<void>();
						},
					} as unknown as AgyConnection;
					const transport = new FakeTransport(connection);
					harness.transports.push(transport);
					return Promise.resolve(transport);
				},
			});

			const u1 = user("first");
			const turn1 = await harness.step([u1], host, undefined, { sessionId: "sess-owned" });
			const convId = harness.sessions[0]!;
			expect(host.conversationId).toBe(convId);

			// Start turn 2 and abort it after agy writes uncommitted rows to the DB.
			const abort = new AbortController();
			const abortedTurn = harness.step([u1, turn1.output, user("aborted")], host, undefined, {
				sessionId: "sess-owned",
				signal: abort.signal,
			});
			await abortPromptStarted.promise;
			await Promise.resolve();
			abort.abort();
			await expect(abortedTurn).rejects.toThrow("Request was aborted");

			// Turn 3 rewinds to turn 1's checkpoint with a new user prompt -> must unload, truncate in place, and load same id.
			const retried = await harness.step([u1, turn1.output, user("retried")], host, undefined, {
				sessionId: "sess-owned",
			});

			expect(retried.output.content).toEqual([{ type: "text", text: "retried reply" }]);
			expect(forkCalls).toEqual([]);
			expect(harness.loadSessions).toEqual([convId]);
			expect(events).toEqual([`new:${convId}`, `close:${convId}`, `load:${convId}`]);
			expect(promptSessions).toEqual([convId, convId, convId]);
			expect(host.conversationId).toBe(convId);
			const dbFiles = fs
				.readdirSync(path.join(harness.geminiDir, "antigravity-cli", "conversations"))
				.filter(name => name.endsWith(".db"));
			expect(dbFiles).toEqual([`${convId}.db`]);
		} finally {
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("still forks to a new UUID when rewinding behind a later committed checkpoint and leaves source store intact", async () => {
		const harness = new Harness();
		try {
			const forkCalls: unknown[] = [];
			const promptSessions: string[] = [];
			let turnNumber = 0;

			const host = new AgyHost({
				schedule: harness.schedule,
				startTransport: options => {
					const controller = new AbortController();
					const connection = {
						signal: controller.signal,
						initialize: async () => ({
							agentCapabilities: { sessionCapabilities: { fork: {} } },
						}),
						newSession: async () => {
							const sessionId = crypto.randomUUID();
							harness.sessions.push(sessionId);
							const storePath = conversationStorePath(harness.geminiDir, sessionId);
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
									CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, data BLOB NOT NULL);
									CREATE TABLE parent_references (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);
									CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);
									CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);
								`);
								db.run(
									"INSERT INTO trajectory_meta (cascade_id, trajectory_id, trajectory_type) VALUES (?, ?, ?)",
									[sessionId, crypto.randomUUID(), 1],
								);
								db.run("INSERT INTO steps (idx, step_type, data) VALUES (0, 10, ?), (1, 20, ?)", [
									Buffer.from("step-0"),
									Buffer.from("step-1"),
								]);
								db.run("INSERT INTO gen_metadata (idx, data) VALUES (0, ?)", [Buffer.from("gen-0")]);
								db.run("INSERT INTO executor_metadata (idx, data) VALUES (0, ?)", [Buffer.from("exec-0")]);
							} finally {
								db.close();
							}
							return { sessionId, configOptions: [] };
						},
						loadSession: async (params: { sessionId: string }) => {
							harness.loadSessions.push(params.sessionId);
							return { configOptions: [] };
						},
						closeSession: async () => ({}),
						unstable_forkSession: async (params: unknown) => {
							forkCalls.push(params);
							return { sessionId: crypto.randomUUID(), configOptions: [] };
						},
						setSessionConfigOption: async () => ({ configOptions: [] }),
						prompt: async (params: { sessionId: string }) => {
							turnNumber++;
							promptSessions.push(params.sessionId);
							if (turnNumber === 2) {
								// Turn 2 commits additional rows to the store before end_turn checkpoints it.
								const db = new Database(conversationStorePath(harness.geminiDir, params.sessionId));
								try {
									db.run("INSERT INTO steps (idx, step_type, data) VALUES (2, 30, ?)", [
										Buffer.from("committed-step-2"),
									]);
									db.run("INSERT INTO gen_metadata (idx, data) VALUES (1, ?)", [
										Buffer.from("committed-gen-1"),
									]);
									db.run("INSERT INTO executor_metadata (idx, data) VALUES (1, ?)", [
										Buffer.from("committed-exec-1"),
									]);
								} finally {
									db.close();
								}
							}
							harness.emitText(options, params.sessionId, `reply ${turnNumber}`);
							return { stopReason: "end_turn" };
						},
						cancel: async () => ({}),
					} as unknown as AgyConnection;
					const transport = new FakeTransport(connection);
					harness.transports.push(transport);
					return Promise.resolve(transport);
				},
			});

			const u1 = user("first");
			const turn1 = await harness.step([u1], host, undefined, { sessionId: "sess-tree" });
			const sourceId = harness.sessions[0]!;
			const u2 = user("branch A");
			await harness.step([u1, turn1.output, u2], host, undefined, { sessionId: "sess-tree" });

			// Now rewind back to turn 1 behind committed turn 2 -> must fork to a new UUID and preserve source DB.
			const branchB = await harness.step([u1, turn1.output, user("branch B")], host, undefined, {
				sessionId: "sess-tree",
			});

			expect(branchB.output.content).toEqual([{ type: "text", text: "reply 3" }]);
			expect(forkCalls).toEqual([]);
			expect(harness.loadSessions).toHaveLength(1);
			const forkedId = harness.loadSessions[0]!;
			expect(forkedId).not.toBe(sourceId);
			expect(host.conversationId).toBe(forkedId);
			expect(promptSessions).toEqual([sourceId, sourceId, forkedId]);

			// Source store still contains turn 2's committed rows intact.
			const sourceDb = new Database(conversationStorePath(harness.geminiDir, sourceId), { readonly: true });
			try {
				expect(sourceDb.query("SELECT idx FROM steps ORDER BY idx").all()).toEqual([
					{ idx: 0 },
					{ idx: 1 },
					{ idx: 2 },
				]);
			} finally {
				sourceDb.close();
			}
		} finally {
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("reloads same-session tip in place across restart and dispose() preserves the persisted store", async () => {
		const harness = new Harness();
		try {
			const { sourceId, storePath, messages } = seedRestoreSource(
				harness.geminiDir,
				harness.model.id,
				"session-resume-same",
			);
			const forkCalls: unknown[] = [];
			const promptSessions: string[] = [];

			const host = new AgyHost({
				schedule: harness.schedule,
				startTransport: options => {
					const controller = new AbortController();
					const exited = Promise.withResolvers<number>();
					const connection = {
						signal: controller.signal,
						initialize: async () => ({
							agentCapabilities: { sessionCapabilities: { fork: {} } },
						}),
						newSession: async () => {
							const sessionId = crypto.randomUUID();
							harness.sessions.push(sessionId);
							return { sessionId, configOptions: [] };
						},
						loadSession: async (params: { sessionId: string }) => {
							harness.loadSessions.push(params.sessionId);
							return { configOptions: [] };
						},
						unstable_forkSession: async (params: unknown) => {
							forkCalls.push(params);
							return { sessionId: crypto.randomUUID(), configOptions: [] };
						},
						closeSession: async () => ({}),
						setSessionConfigOption: async () => ({ configOptions: [] }),
						prompt: async (params: { sessionId: string }) => {
							promptSessions.push(params.sessionId);
							harness.emitText(options, params.sessionId, "resumed in place");
							return { stopReason: "end_turn" };
						},
						cancel: async () => ({}),
					} as unknown as AgyConnection;
					const transport: AgyTransport = {
						connection,
						exited: exited.promise,
						close: () => {
							controller.abort();
							exited.resolve(0);
						},
					};
					return Promise.resolve(transport);
				},
			});

			const writer = await harness.step(messages, host, undefined, { sessionId: "session-resume-same" });

			expect(writer.output.content).toEqual([{ type: "text", text: "resumed in place" }]);
			expect(forkCalls).toEqual([]);
			expect(harness.loadSessions).toEqual([sourceId]);
			expect(harness.sessions).toEqual([]);
			expect(promptSessions).toEqual([sourceId]);
			expect(host.conversationId).toBe(sourceId);

			const dbFiles = fs
				.readdirSync(path.join(harness.geminiDir, "antigravity-cli", "conversations"))
				.filter(name => name.endsWith(".db"));
			expect(dbFiles).toEqual([`${sourceId}.db`]);

			// dispose() must NOT delete a persisted store loaded in place that this host did not create.
			await host.dispose();
			expect(fs.existsSync(storePath)).toBe(true);
			expect(fs.existsSync(path.join(harness.geminiDir, "omp-checkpoints", `${sourceId}.jsonl`))).toBe(true);
		} finally {
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("forks instead of loading in place when a fresh host restores with a different sessionId", async () => {
		// With native sessionCapabilities.fork advertised -> uses unstable_forkSession.
		const nativeHarness = new Harness();
		try {
			const { sourceId, messages } = seedRestoreSource(
				nativeHarness.geminiDir,
				nativeHarness.model.id,
				"session-origin",
			);
			const nativeForkId = crypto.randomUUID();
			const forkCalls: { sessionId: string }[] = [];
			const promptSessions: string[] = [];

			const host = new AgyHost({
				schedule: nativeHarness.schedule,
				startTransport: options => {
					const controller = new AbortController();
					const connection = {
						signal: controller.signal,
						initialize: async () => ({
							agentCapabilities: { sessionCapabilities: { fork: {} } },
						}),
						newSession: async () => {
							const sessionId = crypto.randomUUID();
							nativeHarness.sessions.push(sessionId);
							return { sessionId, configOptions: [] };
						},
						loadSession: async (params: { sessionId: string }) => {
							nativeHarness.loadSessions.push(params.sessionId);
							return { configOptions: [] };
						},
						unstable_forkSession: async (params: { sessionId: string }) => {
							forkCalls.push(params);
							return { sessionId: nativeForkId, configOptions: [] };
						},
						closeSession: async () => ({}),
						setSessionConfigOption: async () => ({ configOptions: [] }),
						prompt: async (params: { sessionId: string }) => {
							promptSessions.push(params.sessionId);
							nativeHarness.emitText(options, params.sessionId, "forked child");
							return { stopReason: "end_turn" };
						},
						cancel: async () => ({}),
					} as unknown as AgyConnection;
					const transport = new FakeTransport(connection);
					nativeHarness.transports.push(transport);
					return Promise.resolve(transport);
				},
			});

			await nativeHarness.step(messages, host, undefined, { sessionId: "session-fork-child" });

			expect(forkCalls).toHaveLength(1);
			expect(forkCalls[0]!.sessionId).toBe(sourceId);
			expect(nativeHarness.loadSessions).toEqual([]);
			expect(promptSessions).toEqual([nativeForkId]);
			expect(host.conversationId).toBe(nativeForkId);
		} finally {
			fs.rmSync(nativeHarness.geminiDir, { recursive: true, force: true });
		}

		// Without sessionCapabilities.fork -> uses SQLite forkConversation to a new UUID.
		const sqliteHarness = new Harness();
		try {
			const { sourceId, messages } = seedRestoreSource(
				sqliteHarness.geminiDir,
				sqliteHarness.model.id,
				"session-origin",
			);
			const promptSessions: string[] = [];

			const host = new AgyHost({
				schedule: sqliteHarness.schedule,
				startTransport: options => {
					const controller = new AbortController();
					const connection = {
						signal: controller.signal,
						initialize: async () => ({
							agentCapabilities: { sessionCapabilities: {} },
						}),
						newSession: async () => {
							const sessionId = crypto.randomUUID();
							sqliteHarness.sessions.push(sessionId);
							return { sessionId, configOptions: [] };
						},
						loadSession: async (params: { sessionId: string }) => {
							sqliteHarness.loadSessions.push(params.sessionId);
							return { configOptions: [] };
						},
						closeSession: async () => ({}),
						setSessionConfigOption: async () => ({ configOptions: [] }),
						prompt: async (params: { sessionId: string }) => {
							promptSessions.push(params.sessionId);
							sqliteHarness.emitText(options, params.sessionId, "sqlite forked child");
							return { stopReason: "end_turn" };
						},
						cancel: async () => ({}),
					} as unknown as AgyConnection;
					const transport = new FakeTransport(connection);
					sqliteHarness.transports.push(transport);
					return Promise.resolve(transport);
				},
			});

			await sqliteHarness.step(messages, host, undefined, { sessionId: "session-fork-child" });

			expect(sqliteHarness.loadSessions).toHaveLength(1);
			const copiedForkId = sqliteHarness.loadSessions[0]!;
			expect(copiedForkId).not.toBe(sourceId);
			expect(promptSessions).toEqual([copiedForkId]);
			expect(host.conversationId).toBe(copiedForkId);
		} finally {
			fs.rmSync(sqliteHarness.geminiDir, { recursive: true, force: true });
		}
	});
});

describe("AgyHost sibling tool calls", () => {
	it("hands parallel MCP calls to omp one step at a time on the same live conversation", async () => {
		const harness = new Harness();
		const outputs: McpToolOutput[] = [];
		const host = new AgyHost({
			schedule: harness.schedule,
			startTransport: options => {
				const connection = {
					signal: new AbortController().signal,
					initialize: async () => ({}),
					newSession: async () => {
						const sessionId = crypto.randomUUID();
						harness.sessions.push(sessionId);
						return { sessionId, configOptions: [] };
					},
					loadSession: async () => ({ configOptions: [] }),
					closeSession: async () => ({}),
					setSessionConfigOption: async () => ({ configOptions: [] }),
					prompt: async (params: { sessionId: string }) => {
						for (const id of ["t1", "t2", "t3"]) {
							options.onUpdate({
								sessionId: params.sessionId,
								update: { sessionUpdate: "tool_call", toolCallId: id, title: "mcp_ide-tools_read_file" },
							});
						}
						// One model response with three sibling calls: agy issues all MCP requests at once.
						outputs.push(
							...(await Promise.all(
								["a", "b", "c"].map(file =>
									options.onCall("read_file", { AbsolutePath: file }, params.sessionId),
								),
							)),
						);
						harness.emitText(options, params.sessionId, "summary");
						return { stopReason: "end_turn" };
					},
					cancel: async () => ({}),
				} as unknown as AgyConnection;
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});

		const messages: Message[] = [user("read a, b and c")];
		const paths: unknown[] = [];
		for (const text of ["A", "B", "C"]) {
			const step = await harness.step(messages, host, [READ_TOOL]);
			expect(step.output.stopReason).toBe("toolUse");
			const call = step.output.content.find(block => block.type === "toolCall");
			paths.push(call?.type === "toolCall" ? call.arguments.path : undefined);
			messages.push(step.output, readResult(step, text));
		}
		const last = await harness.step(messages, host, [READ_TOOL]);

		expect(paths).toEqual(["a", "b", "c"]);
		expect(outputs.map(output => output.content)).toEqual([
			[{ type: "text", text: "A" }],
			[{ type: "text", text: "B" }],
			[{ type: "text", text: "C" }],
		]);
		expect(last.output.stopReason).toBe("stop");
		expect(last.output.content).toEqual([{ type: "text", text: "summary" }]);
		expect(harness.sessions).toHaveLength(1);
		expect(harness.transports).toHaveLength(1);
		expect(harness.transports[0].closed).toBe(false);
	});
});

describe("AgyHost usage of prompts that end without a live step", () => {
	// Totals agy 1.5.29 reported for a cancelled two-call prompt and for a later one-call prompt.
	const EARLIER: AgyUsage = {
		inputTokens: 4_349,
		outputTokens: 262,
		cachedReadTokens: 14_811,
		cachedWriteTokens: 0,
		thoughtTokens: 170,
		totalTokens: 19_422,
	};
	const LATER: AgyUsage = {
		inputTokens: 995,
		outputTokens: 823,
		cachedReadTokens: 34_492,
		cachedWriteTokens: 0,
		thoughtTokens: 0,
		totalTokens: 36_310,
	};
	const model = testModel("antigravity-acp", "antigravity-cli", "agy-test", {
		cost: { input: 3, output: 15, cacheRead: 0.15, cacheWrite: 0 },
	});

	/** A typed connection whose prompts run `prompts` in order; `cancel` ends the prompt it interrupts. */
	function scriptedConnection(
		harness: Harness,
		prompts: ((sessionId: string, cancelled: Promise<void>) => Promise<PromptResponse>)[],
	): AgyConnection {
		let cancelled = Promise.withResolvers<void>();
		return {
			signal: new AbortController().signal,
			initialize: async () => ({ protocolVersion: 1 }),
			newSession: async () => {
				const sessionId = crypto.randomUUID();
				harness.sessions.push(sessionId);
				return { sessionId, configOptions: [] };
			},
			loadSession: async () => ({ configOptions: [] }),
			closeSession: async () => ({}),
			setSessionConfigOption: async () => ({ configOptions: [] }),
			prompt: async params => {
				const next = prompts.shift();
				if (!next) throw new Error("unexpected prompt");
				return next(params.sessionId, cancelled.promise);
			},
			cancel: async () => {
				cancelled.resolve();
				cancelled = Promise.withResolvers<void>();
			},
		};
	}

	function announce(options: AgyTransportOptions, sessionId: string, id: string): void {
		options.onUpdate({
			sessionId,
			update: { sessionUpdate: "tool_call", toolCallId: id, title: "mcp_ide-tools_read_file" },
		});
	}

	async function step(harness: Harness, host: AgyHost, messages: Message[], stepModel = model): Promise<StepWriter> {
		const writer = new StepWriter(stepModel, new AssistantMessageEventStream());
		await host.step(stepModel, { messages, tools: [READ_TOOL] }, { geminiDir: harness.geminiDir }, writer);
		return writer;
	}

	it("bills a prompt cancelled by a detached tool call on the next published step, once", async () => {
		const harness = new Harness();
		const holdLimitMs = 1_000;
		const host = new AgyHost({
			holdLimitMs,
			schedule: harness.schedule,
			startTransport: options => {
				const connection = scriptedConnection(harness, [
					async (sessionId, cancelled) => {
						announce(options, sessionId, "t1");
						void options.onCall("read_file", { AbsolutePath: "a" }, sessionId);
						await cancelled;
						return { stopReason: "cancelled", usage: EARLIER };
					},
					async sessionId => {
						announce(options, sessionId, "t2");
						await options.onCall("read_file", { AbsolutePath: "b" }, sessionId);
						harness.emitText(options, sessionId, "done");
						return { stopReason: "end_turn", usage: LATER };
					},
				]);
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});
		try {
			const messages: Message[] = [user("read a, then b")];
			const parked = await step(harness, host, messages);
			expect(parked.output.usage.totalTokens).toBe(0);
			// omp's tool outlives the hold limit: the host cancels agy's prompt and keeps running the tool.
			const hold = harness.timers.find(timer => timer.delayMs === holdLimitMs && !timer.cancelled);
			hold!.callback();
			messages.push(parked.output, readResult(parked, "A"));

			const late = await step(harness, host, messages);
			expect(late.output.stopReason).toBe("toolUse");
			expect(late.output.usage).toMatchObject({
				input: 4_349,
				output: 262,
				cacheRead: 14_811,
				totalTokens: 4_349 + 262 + 14_811,
				reasoningTokens: 170,
				// agy reported no occupancy for this prompt yet, so the step must not anchor context accounting.
				contextTokens: 0,
			});
			expect(late.output.usage.cost.total).toBeCloseTo(0.01919865, 9);
			messages.push(late.output, readResult(late, "B"));

			const last = await step(harness, host, messages);
			expect(last.output.stopReason).toBe("stop");
			expect(last.output.usage).toMatchObject({ input: 995, output: 823, cacheRead: 34_492, totalTokens: 36_310 });
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("emits occupied contextTokens from usage_update and reasoningTokens on final turn while parked tool steps carry zero billed tokens", async () => {
		const harness = new Harness();
		const host = new AgyHost({
			schedule: harness.schedule,
			startTransport: options => {
				const connection = scriptedConnection(harness, [
					async sessionId => {
						options.onUpdate({
							sessionId,
							update: { sessionUpdate: "usage_update", used: 64_000, size: 1_000_000 },
						});
						announce(options, sessionId, "t1");
						await options.onCall("read_file", { AbsolutePath: "a" }, sessionId);
						options.onUpdate({
							sessionId,
							update: { sessionUpdate: "usage_update", used: 92_500, size: 1_000_000 },
						});
						harness.emitText(options, sessionId, "done");
						return { stopReason: "end_turn", usage: EARLIER };
					},
				]);
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});
		try {
			const messages: Message[] = [user("read a")];
			const parked = await step(harness, host, messages);
			expect(parked.output.stopReason).toBe("toolUse");
			expect(parked.output.usage).toMatchObject({
				input: 0,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 0,
				contextTokens: 64_000,
			});
			expect(parked.output.usage.reasoningTokens).toBeUndefined();
			messages.push(parked.output, readResult(parked, "A"));

			const last = await step(harness, host, messages);
			expect(last.output.stopReason).toBe("stop");
			expect(last.output.usage).toMatchObject({
				input: 4_349,
				output: 262,
				cacheRead: 14_811,
				totalTokens: 19_422,
				contextTokens: 92_500,
				reasoningTokens: 170,
			});
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("runs a tool call whose announcement arrives late, then orders the next call after its own announcement", async () => {
		const harness = new Harness();
		const announcementTimeoutMs = 2_000;
		const host = new AgyHost({
			announcementTimeoutMs,
			schedule: harness.schedule,
			startTransport: options => {
				const connection = scriptedConnection(harness, [
					async sessionId => {
						const result = options.onCall("read", { path: "a" }, sessionId);
						// ACP lags MCP: the wait for the announcement expires before agy's tool_call update lands.
						harness.timers.find(timer => timer.delayMs === announcementTimeoutMs && !timer.cancelled)!.callback();
						if ((await result).isError) throw new Error("late-announced call was rejected");
						announce(options, sessionId, "t1");
						// The late t1 must not stand in for t2: text agy streamed before t2 belongs ahead of the call.
						const second = options.onCall("read", { path: "b" }, sessionId);
						// Drain microtasks so an already-credited announcement would let b park before agy's ACP channel catches up.
						for (let tick = 0; tick < 10; tick++) await Promise.resolve();
						harness.emitText(options, sessionId, "reading b");
						announce(options, sessionId, "t2");
						await second;
						harness.emitText(options, sessionId, "done");
						return { stopReason: "end_turn" };
					},
				]);
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});
		try {
			const messages: Message[] = [user("read a")];
			const parked = await step(harness, host, messages);
			expect(parked.output.stopReason).toBe("toolUse");
			messages.push(parked.output, readResult(parked, "A"));

			const next = await step(harness, host, messages);
			expect(next.output.stopReason).toBe("toolUse");
			expect(next.output.content.map(block => block.type)).toEqual(["text", "toolCall"]);
			expect(next.output.content[0]).toEqual({ type: "text", text: "reading b" });
			messages.push(next.output, readResult(next, "B"));

			const last = await step(harness, host, messages);
			expect(last.output.stopReason).toBe("stop");
			expect(last.output.content).toEqual([{ type: "text", text: "done" }]);
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("drops a cancelled prompt's usage when the next step runs on another model", async () => {
		const harness = new Harness();
		const holdLimitMs = 1_000;
		const otherModel = testModel("antigravity-acp", "antigravity-cli", "agy-test-other", {
			cost: { input: 1, output: 5, cacheRead: 0.1, cacheWrite: 0 },
		});
		const detached = Promise.withResolvers<McpToolOutput>();
		const host = new AgyHost({
			holdLimitMs,
			schedule: harness.schedule,
			startTransport: options => {
				const connection = scriptedConnection(harness, [
					async (sessionId, cancelled) => {
						announce(options, sessionId, "t1");
						// Settles once the host has detached the call, so a model switch keeps the conversation.
						options.onCall("read_file", { AbsolutePath: "a" }, sessionId).then(detached.resolve);
						await cancelled;
						return { stopReason: "cancelled", usage: EARLIER };
					},
					async sessionId => {
						// Parks before this prompt reports usage, so only the model check keeps the old totals off it.
						announce(options, sessionId, "t2");
						await options.onCall("read_file", { AbsolutePath: "b" }, sessionId);
						harness.emitText(options, sessionId, "done");
						return { stopReason: "end_turn", usage: LATER };
					},
				]);
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});
		try {
			const messages: Message[] = [user("read a, then b")];
			const parked = await step(harness, host, messages);
			const hold = harness.timers.find(timer => timer.delayMs === holdLimitMs && !timer.cancelled);
			hold!.callback();
			await detached.promise;
			messages.push(parked.output, readResult(parked, "A"));

			const switched = await step(harness, host, messages, otherModel);
			expect(harness.sessions).toHaveLength(1);
			expect(switched.output.model).toBe("agy-test-other");
			expect(switched.output.stopReason).toBe("toolUse");
			expect(switched.output.usage.totalTokens).toBe(0);
			expect(switched.output.usage.cost.total).toBe(0);
			messages.push(switched.output, readResult(switched, "B"));

			const last = await step(harness, host, messages, otherModel);
			expect(last.output.stopReason).toBe("stop");
			expect(last.output.usage).toMatchObject({ input: 995, output: 823, cacheRead: 34_492, totalTokens: 36_310 });
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("adds a prompt ended by a steering message to the turn that finishes after it", async () => {
		const harness = new Harness();
		const host = new AgyHost({
			schedule: harness.schedule,
			startTransport: options => {
				const steered = Promise.withResolvers<void>();
				let toolResult: Promise<McpToolOutput> | undefined;
				const connection = scriptedConnection(harness, [
					async sessionId => {
						announce(options, sessionId, "t1");
						toolResult = options.onCall("read_file", { AbsolutePath: "a" }, sessionId);
						await steered.promise;
						return { stopReason: "end_turn", usage: EARLIER };
					},
					async sessionId => {
						steered.resolve();
						await toolResult;
						harness.emitText(options, sessionId, "done");
						return { stopReason: "end_turn", usage: LATER };
					},
				]);
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});
		try {
			const messages: Message[] = [user("read a")];
			const parked = await step(harness, host, messages);
			messages.push(parked.output, readResult(parked, "A"), user("also say done"));

			const last = await step(harness, host, messages);
			expect(last.output.stopReason).toBe("stop");
			expect(last.output.usage).toMatchObject({
				input: 4_349 + 995,
				output: 262 + 823,
				cacheRead: 14_811 + 34_492,
				totalTokens: 19_422 + 36_310,
				reasoningTokens: 170,
			});
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("keeps steering alive past the cancel timeout while agy settles the previous prompt", async () => {
		const harness = new Harness();
		const cancelTimeoutMs = 5;
		const steerTimeoutMs = 40;
		let releasePrevious!: () => void;
		const host = new AgyHost({
			cancelTimeoutMs,
			steerTimeoutMs,
			schedule: harness.schedule,
			startTransport: options => {
				const previous = Promise.withResolvers<void>();
				releasePrevious = previous.resolve;
				let toolResult: Promise<McpToolOutput> | undefined;
				const connection = scriptedConnection(harness, [
					async sessionId => {
						announce(options, sessionId, "t1");
						toolResult = options.onCall("read", { path: "a" }, sessionId);
						await previous.promise;
						return { stopReason: "end_turn", usage: EARLIER };
					},
					async sessionId => {
						await toolResult;
						harness.emitText(options, sessionId, "done");
						return { stopReason: "end_turn", usage: LATER };
					},
				]);
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});
		try {
			const messages: Message[] = [user("read a")];
			const parked = await step(harness, host, messages);
			messages.push(parked.output, readResult(parked, "A"), user("also say done"));
			const steered = step(harness, host, messages);
			// Let the steer prompt start, then fire the cancel cliff before agy settles the previous prompt.
			for (let round = 0; round < 10; round++) {
				await Bun.sleep(0);
				for (const timer of [...harness.timers]) {
					if (timer.delayMs === cancelTimeoutMs && !timer.cancelled) timer.callback();
				}
			}
			releasePrevious();
			const finished = await steered;
			expect(harness.sessions).toHaveLength(1);
			expect(finished.output.stopReason).toBe("stop");
			expect(harness.transports[0]!.closed).toBe(false);
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("keeps steering alive past the startup timeout cap while agy settles the previous prompt", async () => {
		const harness = new Harness();
		const cancelTimeoutMs = 5;
		const steerTimeoutMs = 200;
		const startupTimeoutMs = 20;
		let releasePrevious!: () => void;
		const host = new AgyHost({
			cancelTimeoutMs,
			steerTimeoutMs,
			startupTimeoutMs,
			schedule: harness.schedule,
			startTransport: options => {
				const previous = Promise.withResolvers<void>();
				releasePrevious = previous.resolve;
				let toolResult: Promise<McpToolOutput> | undefined;
				const connection = scriptedConnection(harness, [
					async sessionId => {
						announce(options, sessionId, "t1");
						toolResult = options.onCall("read", { path: "a" }, sessionId);
						await previous.promise;
						return { stopReason: "end_turn", usage: EARLIER };
					},
					async sessionId => {
						await toolResult;
						harness.emitText(options, sessionId, "done");
						return { stopReason: "end_turn", usage: LATER };
					},
				]);
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});
		try {
			const messages: Message[] = [user("read a")];
			const parked = await step(harness, host, messages);
			messages.push(parked.output, readResult(parked, "A"), user("also say done"));
			const steered = step(harness, host, messages);
			// Let the steer prompt start, then fire the startup cap before agy settles the previous prompt.
			for (let round = 0; round < 10; round++) {
				await Bun.sleep(0);
				for (const timer of [...harness.timers]) {
					if (timer.delayMs === startupTimeoutMs && !timer.cancelled) timer.callback();
				}
			}
			releasePrevious();
			const finished = await steered;
			expect(harness.sessions).toHaveLength(1);
			expect(finished.output.stopReason).toBe("stop");
			expect(harness.transports[0]!.closed).toBe(false);
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("reports canAcceptLiveTurn true for a single parked tool call and false for queued sibling calls or an in-flight step", async () => {
		const harness = new Harness();
		const inflightEntered = Promise.withResolvers<void>();
		const holdStep = Promise.withResolvers<void>();
		const nonAcpModel = testModel("anthropic-messages", "anthropic", "claude-sonnet-4-5");
		const host = new AgyHost({
			schedule: harness.schedule,
			startTransport: options => {
				const connection = scriptedConnection(harness, [
					async sessionId => {
						announce(options, sessionId, "t1");
						announce(options, sessionId, "t2");
						const first = options.onCall("read_file", { AbsolutePath: "a" }, sessionId);
						const second = options.onCall("read_file", { AbsolutePath: "b" }, sessionId);
						await Promise.all([first, second]);
						inflightEntered.resolve();
						await holdStep.promise;
						harness.emitText(options, sessionId, "done");
						return { stopReason: "end_turn" };
					},
				]);
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});
		const sessions = new Map([["antigravity-acp:sess-1", host]]);
		try {
			expect(host.canAcceptLiveTurn).toBe(true);
			expect(antigravityCliCanReuseLiveSession(model, sessions, "sess-1")).toBe(true);
			expect(antigravityCliCanReuseLiveSession(nonAcpModel, sessions, "sess-1")).toBe(false);

			const messages: Message[] = [user("read a and b")];
			// First call parks while sibling call `b` stays queued behind it.
			const firstCall = await step(harness, host, messages);
			expect(host.canAcceptLiveTurn).toBe(false);
			expect(antigravityCliCanReuseLiveSession(model, sessions, "sess-1")).toBe(false);

			// Answering the first call pops the last sibling, leaving zero queued siblings.
			messages.push(firstCall.output, readResult(firstCall, "A"));
			const secondCall = await step(harness, host, messages);
			expect(host.canAcceptLiveTurn).toBe(true);
			expect(antigravityCliCanReuseLiveSession(model, sessions, "sess-1")).toBe(true);

			// While a step is actively in flight, live reuse is blocked until it settles.
			messages.push(secondCall.output, readResult(secondCall, "B"));
			const inflight = step(harness, host, messages);
			await inflightEntered.promise;
			expect(host.canAcceptLiveTurn).toBe(false);
			expect(antigravityCliCanReuseLiveSession(model, sessions, "sess-1")).toBe(false);

			holdStep.resolve();
			const finished = await inflight;
			expect(finished.output.stopReason).toBe("stop");
			expect(host.canAcceptLiveTurn).toBe(true);
			expect(antigravityCliCanReuseLiveSession(model, sessions, "sess-1")).toBe(true);
		} finally {
			holdStep.resolve();
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});
});

describe("AgyHost on-disk conversations", () => {
	/** An agy-shaped store, as agy creates one for a new conversation. */
	function createStore(geminiDir: string, id: string): void {
		const file = conversationStorePath(geminiDir, id);
		fs.mkdirSync(path.dirname(file), { recursive: true });
		const db = new Database(file);
		try {
			db.run("CREATE TABLE trajectory_meta (cascade_id TEXT, trajectory_id TEXT)");
			db.run("CREATE TABLE steps (idx INTEGER PRIMARY KEY, data TEXT)");
			db.run("INSERT INTO trajectory_meta VALUES (?, ?)", [id, crypto.randomUUID()]);
		} finally {
			db.close();
		}
	}

	function storedSteps(geminiDir: string, id: string): string[] {
		const db = new Database(conversationStorePath(geminiDir, id), { readonly: true });
		try {
			return db
				.query<{ data: string }, []>("SELECT data FROM steps ORDER BY idx")
				.all()
				.map(row => row.data);
		} finally {
			db.close();
		}
	}

	const promptText = (blocks: ContentBlock[]) =>
		blocks.map(block => (block.type === "text" ? block.text : "")).join("");

	/** Records each prompt as a step, as agy does; the first prompt parks a `read` call until answered or cancelled. */
	function toolLoop(harness: Harness, prompts: ContentBlock[][], failIn?: string) {
		return (options: AgyTransportOptions): Promise<AgyTransport> => {
			const cancelled = Promise.withResolvers<void>();
			const connection = {
				signal: new AbortController().signal,
				initialize: async () => ({ protocolVersion: 1 }),
				newSession: async () => {
					const sessionId = crypto.randomUUID();
					createStore(options.geminiDir, sessionId);
					harness.sessions.push(sessionId);
					return { sessionId, configOptions: [] };
				},
				loadSession: async (params: { sessionId: string }) => {
					harness.loadSessions.push(params.sessionId);
					return { configOptions: [] };
				},
				closeSession: async () => ({}),
				setSessionConfigOption: async () => ({ configOptions: [] }),
				prompt: async (params: { sessionId: string; prompt: ContentBlock[] }): Promise<PromptResponse> => {
					prompts.push(params.prompt);
					const db = new Database(conversationStorePath(options.geminiDir, params.sessionId));
					try {
						db.run("INSERT INTO steps (data) VALUES (?)", [promptText(params.prompt)]);
					} finally {
						db.close();
					}
					if (options.geminiDir === failIn) throw new Error("quota exhausted");
					if (prompts.length === 1) {
						options.onUpdate({
							sessionId: params.sessionId,
							update: { sessionUpdate: "tool_call", toolCallId: "t1", title: "mcp_ide-tools_read" },
						});
						const answered = options.onCall("read", { path: "a" }, params.sessionId).then(() => true);
						if (!(await Promise.race([answered, cancelled.promise.then(() => false)]))) {
							return { stopReason: "cancelled" };
						}
					}
					harness.emitText(options, params.sessionId, "done");
					return { stopReason: "end_turn" };
				},
				cancel: async () => cancelled.resolve(),
			} as unknown as AgyConnection;
			const transport = new FakeTransport(connection);
			harness.transports.push(transport);
			return Promise.resolve(transport);
		};
	}

	async function run(
		host: AgyHost,
		harness: Harness,
		messages: Message[],
		geminiDir: string,
		credentialVersion: string,
	) {
		const writer = harness.writer();
		await host.step(
			harness.model,
			{ messages, tools: [READ_TOOL] } as Context,
			{ geminiDir, credentialVersion },
			writer,
		);
		return writer;
	}

	it("continues the on-disk conversation in a new host after agy stopped at a tool call", async () => {
		const harness = new Harness();
		const prompts: ContentBlock[][] = [];
		const options = { schedule: harness.schedule, startTransport: toolLoop(harness, prompts) };
		const first = new AgyHost(options);
		const second = new AgyHost(options);
		try {
			const messages: Message[] = [user("read a")];
			const parked = await run(first, harness, messages, harness.geminiDir, "v1");
			first.close();
			messages.push(parked.output, readResult(parked, "contents of a"));

			const answer = await run(second, harness, messages, harness.geminiDir, "v1");

			expect(answer.output.stopReason).toBe("stop");
			expect(harness.sessions).toHaveLength(1);
			expect(harness.loadSessions).toHaveLength(1);
			// The new host continues its own copy, never the store the first host may still write.
			expect(harness.loadSessions[0]).not.toBe(harness.sessions[0]);
			expect(storedSteps(harness.geminiDir, harness.loadSessions[0]!)[0]).toContain("read a");
			expect(promptText(prompts[1]!)).toContain("contents of a");
			expect(promptText(prompts[1]!)).not.toContain("conversation-checkpoint");
		} finally {
			second.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("carries the latest conversation across account rotations without replaying it", async () => {
		const harness = new Harness();
		const prompts: ContentBlock[][] = [];
		const host = new AgyHost({ schedule: harness.schedule, startTransport: toolLoop(harness, prompts) });
		const accountA = path.join(harness.geminiDir, "a");
		const accountB = path.join(harness.geminiDir, "b");
		try {
			const messages: Message[] = [user("read a")];
			const parked = await run(host, harness, messages, accountA, "a");
			messages.push(parked.output, readResult(parked, "contents of a"));
			const answered = await run(host, harness, messages, accountB, "b");
			messages.push(answered.output, user("summarize"));

			const back = await run(host, harness, messages, accountA, "a");

			expect(back.output.stopReason).toBe("stop");
			expect(harness.sessions).toHaveLength(1);
			expect(harness.loadSessions).toHaveLength(2);
			expect(harness.loadSessions).not.toContain(harness.sessions[0]);
			// Back under the first account, agy holds the turn that ran under the second.
			const steps = storedSteps(accountA, harness.loadSessions[1]!);
			expect(steps.some(step => step.includes("contents of a"))).toBe(true);
			expect(steps.at(-1)).toContain("summarize");
			expect(prompts.slice(1).some(prompt => promptText(prompt).includes("conversation-checkpoint"))).toBe(false);
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("keeps the conversation when the first step under a rotated account fails", async () => {
		const harness = new Harness();
		const prompts: ContentBlock[][] = [];
		const accountA = path.join(harness.geminiDir, "a");
		const accountB = path.join(harness.geminiDir, "b");
		const accountC = path.join(harness.geminiDir, "c");
		const host = new AgyHost({ schedule: harness.schedule, startTransport: toolLoop(harness, prompts, accountB) });
		try {
			const messages: Message[] = [user("read a")];
			const parked = await run(host, harness, messages, accountA, "a");
			messages.push(parked.output, readResult(parked, "contents of a"));
			await expect(run(host, harness, messages, accountB, "b")).rejects.toThrow("quota exhausted");

			const answer = await run(host, harness, messages, accountC, "c");

			expect(answer.output.stopReason).toBe("stop");
			expect(harness.sessions).toHaveLength(1);
			expect(promptText(prompts.at(-1)!)).toContain("contents of a");
			expect(promptText(prompts.at(-1)!)).not.toContain("conversation-checkpoint");
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("reloads an owned tip checkpoint in place after close() instead of forking a new UUID", async () => {
		const harness = new Harness();
		const prompts: ContentBlock[][] = [];
		const forkCalls: unknown[] = [];

		function createCheckpointStore(geminiDir: string, id: string): void {
			const file = conversationStorePath(geminiDir, id);
			fs.mkdirSync(path.dirname(file), { recursive: true });
			const db = new Database(file);
			try {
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
					id,
					crypto.randomUUID(),
					1,
				]);
			} finally {
				db.close();
			}
		}

		function appendCheckpointRows(geminiDir: string, id: string, text: string): void {
			const db = new Database(conversationStorePath(geminiDir, id));
			try {
				const next = (table: string) =>
					db.query<{ n: number }, []>(`SELECT coalesce(max(idx) + 1, 0) AS n FROM ${table}`).get()?.n ?? 0;
				db.run("INSERT INTO steps (idx, step_type, data) VALUES (?, 10, ?)", [next("steps"), Buffer.from(text)]);
				db.run("INSERT INTO gen_metadata (idx, data) VALUES (?, ?)", [next("gen_metadata"), Buffer.from(text)]);
				db.run("INSERT INTO executor_metadata (idx, data) VALUES (?, ?)", [
					next("executor_metadata"),
					Buffer.from(text),
				]);
			} finally {
				db.close();
			}
		}

		const host = new AgyHost({
			schedule: harness.schedule,
			startTransport: options => {
				const connection = {
					signal: new AbortController().signal,
					initialize: async () => ({
						protocolVersion: 1,
						agentCapabilities: { sessionCapabilities: { fork: {} } },
					}),
					newSession: async () => {
						const sessionId = crypto.randomUUID();
						createCheckpointStore(options.geminiDir, sessionId);
						harness.sessions.push(sessionId);
						return { sessionId, configOptions: [] };
					},
					loadSession: async (params: { sessionId: string }) => {
						harness.loadSessions.push(params.sessionId);
						return { configOptions: [] };
					},
					unstable_forkSession: async (params: unknown) => {
						forkCalls.push(params);
						return { sessionId: crypto.randomUUID(), configOptions: [] };
					},
					closeSession: async () => ({}),
					setSessionConfigOption: async () => ({ configOptions: [] }),
					prompt: async (params: { sessionId: string; prompt: ContentBlock[] }): Promise<PromptResponse> => {
						prompts.push(params.prompt);
						appendCheckpointRows(options.geminiDir, params.sessionId, promptText(params.prompt));
						harness.emitText(options, params.sessionId, `reply-${prompts.length}`);
						return { stopReason: "end_turn" };
					},
					cancel: async () => ({}),
				} as unknown as AgyConnection;
				const exited = Promise.withResolvers<number>();
				const transport: AgyTransport & { closed: boolean } = {
					connection,
					exited: exited.promise,
					closed: false,
					close() {
						this.closed = true;
						exited.resolve(0);
					},
				};
				harness.transports.push(transport as unknown as FakeTransport);
				return Promise.resolve(transport);
			},
		});

		try {
			const messages: Message[] = [user("initial task")];
			const first = await run(host, harness, messages, harness.geminiDir, "v1");
			expect(first.output.providerPayload?.type).toBe("antigravityCli");
			expect(
				first.output.providerPayload?.type === "antigravityCli" && first.output.providerPayload.checkpoint,
			).toBeTruthy();

			// Simulate subagent park: close() kills the ACP transport, retainClosedForRevive() keeps ownership.
			host.close();
			expect(harness.transports[0]!.closed).toBe(true);
			const retained = host.retainClosedForRevive();
			expect(retained).toBe(host);

			// Follow-up turn on the retained closed host loads the same conversation UUID in place without forking.
			messages.push(first.output, user("follow-up fix"));
			const second = await run(host, harness, messages, harness.geminiDir, "v1");

			expect(second.output.stopReason).toBe("stop");
			expect(forkCalls).toEqual([]);
			expect(harness.sessions).toHaveLength(1);
			expect(harness.loadSessions).toEqual([harness.sessions[0]]);
			expect(host.conversationId).toBe(harness.sessions[0]);
			expect(promptText(prompts[1]!)).toBe("follow-up fix");
			expect(promptText(prompts[1]!)).not.toContain("Earlier conversation");

			// If a failed prompt left extra steps past the checkpoint (rewind), the same owned host must still fork.
			host.close();
			appendCheckpointRows(harness.geminiDir, harness.sessions[0]!, "failed-attempt-residue");
			messages.push(second.output, user("after failed attempt"));
			const third = await run(host, harness, messages, harness.geminiDir, "v1");

			expect(third.output.stopReason).toBe("stop");
			expect(forkCalls).toEqual([]);
			expect(harness.loadSessions).toHaveLength(2);
			expect(harness.loadSessions[1]).not.toBe(harness.sessions[0]);
			expect(host.conversationId).toBe(harness.loadSessions[1]);

			// After full dispose(), ownership is cleared and retainClosedForRevive() returns undefined.
			await host.dispose();
			expect(host.retainClosedForRevive()).toBeUndefined();
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});
});

describe("AgyHost tool-result text caps and artifact recovery", () => {
	const BASH_TOOL = {
		name: "bash",
		description: "Run a shell command",
		parameters: { type: "object", properties: { command: { type: "string" } }, required: ["command"] },
	};
	const GREP_TOOL = {
		name: "grep",
		description: "Search files",
		parameters: {
			type: "object",
			properties: {
				pattern: { type: "string" },
				path: { type: "string" },
				case: { type: "boolean" },
			},
			required: ["pattern", "path"],
		},
	};
	const WAIT_TOOL = {
		name: "wait",
		description: "Wait for jobs",
		parameters: { type: "object", properties: { timeout: { type: "number" } } },
	};
	const ALL_TOOLS = [READ_TOOL, BASH_TOOL, GREP_TOOL, WAIT_TOOL];

	function mcpOutputText(output: McpToolOutput): string {
		return output.content
			.filter((part): part is { type: "text"; text: string } => part.type === "text")
			.map(part => part.text)
			.join("\n");
	}

	function blocksText(blocks: readonly ContentBlock[]): string {
		return blocks
			.filter((part): part is Extract<ContentBlock, { type: "text" }> => part.type === "text")
			.map(part => part.text)
			.join("\n");
	}

	function resultForStep(
		writer: StepWriter,
		content: ToolResultMessage["content"],
		overrides: Partial<ToolResultMessage> = {},
	): ToolResultMessage {
		const call = writer.output.content.find(block => block.type === "toolCall");
		if (call?.type !== "toolCall") throw new Error("step emitted no tool call");
		return {
			role: "toolResult",
			toolCallId: call.id,
			toolName: call.name,
			content,
			isError: false,
			timestamp: 0,
			...overrides,
		};
	}

	function createSingleToolHost(
		harness: Harness,
		agyToolName: string,
		agyArgs: Record<string, unknown>,
		hostOptions: { holdLimitMs?: number; mcpInlineBytes?: number } = {},
	): {
		host: AgyHost;
		prompts: ContentBlock[][];
		mcpOutputs: McpToolOutput[];
	} {
		const prompts: ContentBlock[][] = [];
		const mcpOutputs: McpToolOutput[] = [];
		const host = new AgyHost({
			schedule: harness.schedule,
			...hostOptions,
			startTransport: options => {
				let cancelled = Promise.withResolvers<void>();
				let activePrompt: PromiseWithResolvers<PromptResponse> | undefined;
				let parkedCall: Promise<McpToolOutput> | undefined;
				const connection = {
					signal: new AbortController().signal,
					initialize: async () => ({ protocolVersion: 1 }),
					newSession: async () => {
						const sessionId = crypto.randomUUID();
						harness.sessions.push(sessionId);
						return { sessionId, configOptions: [] };
					},
					loadSession: async () => ({ configOptions: [] }),
					closeSession: async () => ({}),
					setSessionConfigOption: async () => ({ configOptions: [] }),
					prompt: async (params: { sessionId: string; prompt: ContentBlock[] }): Promise<PromptResponse> => {
						prompts.push(params.prompt);
						if (prompts.length === 1) {
							activePrompt = Promise.withResolvers<PromptResponse>();
							options.onUpdate({
								sessionId: params.sessionId,
								update: {
									sessionUpdate: "tool_call",
									toolCallId: "t1",
									title: `mcp_ide-tools_${agyToolName}`,
								},
							});
							const callPromise = options.onCall(agyToolName, agyArgs, params.sessionId);
							parkedCall = callPromise;
							const winner = await Promise.race([
								callPromise.then(output => ({ kind: "output" as const, output })),
								cancelled.promise.then(() => ({ kind: "cancelled" as const })),
								activePrompt.promise.then(response => ({ kind: "steered" as const, response })),
							]);
							if (winner.kind === "cancelled") {
								parkedCall = undefined;
								return { stopReason: "cancelled" };
							}
							if (winner.kind === "steered") {
								return winner.response;
							}
							parkedCall = undefined;
							mcpOutputs.push(winner.output);
							harness.emitText(options, params.sessionId, "done");
							return { stopReason: "end_turn" };
						}
						// Steering prompt settles the parked prompt first, then waits for the MCP reply to resume.
						if (activePrompt) {
							const prior = activePrompt;
							activePrompt = undefined;
							prior.resolve({ stopReason: "end_turn" });
						}
						if (parkedCall) {
							const pending = parkedCall;
							parkedCall = undefined;
							mcpOutputs.push(await pending);
						}
						harness.emitText(options, params.sessionId, "done");
						return { stopReason: "end_turn" };
					},
					cancel: async () => {
						cancelled.resolve();
						cancelled = Promise.withResolvers<void>();
					},
				} as unknown as AgyConnection;
				const transport = new FakeTransport(connection);
				harness.transports.push(transport);
				return Promise.resolve(transport);
			},
		});
		return { host, prompts, mcpOutputs };
	}

	it("delivers small text results byte-for-byte unchanged on MCP without spilling", async () => {
		const harness = new Harness();
		const { host, prompts, mcpOutputs } = createSingleToolHost(harness, "read_file", { AbsolutePath: "/repo/a.ts" });
		let savedCount = 0;
		try {
			const smallText = "small exact payload\nline 2\n";
			const messages: Message[] = [user("read a.ts")];
			const parked = await harness.step(messages, host, ALL_TOOLS);
			messages.push(parked.output, resultForStep(parked, [{ type: "text", text: smallText }]));

			const done = await harness.step(messages, host, ALL_TOOLS, {
				saveArtifact: async () => {
					savedCount++;
					return "local://unused.log";
				},
			});
			expect(done.output.stopReason).toBe("stop");
			expect(savedCount).toBe(0);
			expect(prompts).toHaveLength(1);
			expect(mcpOutputs).toEqual([{ content: [{ type: "text", text: smallText }], isError: false }]);
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("caps oversized results to each per-tool default budget and saves complete output via session saveArtifact", async () => {
		const cases = [
			{
				agyName: "read_file",
				agyArgs: { AbsolutePath: "/repo/big.ts" },
				budget: AGY_TOOL_RESULT_TEXT_BUDGETS.read!,
			},
			{
				agyName: "run_command",
				agyArgs: { CommandLine: "cat big.log" },
				budget: AGY_TOOL_RESULT_TEXT_BUDGETS.bash!,
			},
			{
				agyName: "wait",
				agyArgs: { timeout: 5 },
				budget: AGY_TOOL_RESULT_TEXT_BUDGETS.wait!,
			},
			{
				agyName: "grep_search",
				agyArgs: { SearchPath: "/repo", Query: "needle" },
				budget: AGY_TOOL_RESULT_TEXT_BUDGETS.grep!,
			},
		] as const;

		for (const { agyName, agyArgs, budget } of cases) {
			const harness = new Harness();
			const { host, prompts, mcpOutputs } = createSingleToolHost(harness, agyName, agyArgs);
			const artifacts = new Map<string, string>();
			try {
				const oversized = Array.from(
					{ length: 300 },
					(_, i) => `${agyName}-row-${String(i).padStart(3, "0")}: ${"v".repeat(50)}`,
				).join("\n");
				const messages: Message[] = [user(`run ${agyName}`)];
				const parked = await harness.step(messages, host, ALL_TOOLS);
				messages.push(parked.output, resultForStep(parked, [{ type: "text", text: oversized }]));

				const done = await harness.step(messages, host, ALL_TOOLS, {
					saveArtifact: async content => {
						const ref = `local://${artifacts.size + 1}.log`;
						artifacts.set(ref, content);
						return ref;
					},
				});

				expect(done.output.stopReason).toBe("stop");
				// Capped result fits inline in MCP; no extra uncapped ACP prompt block is sent.
				expect(prompts).toHaveLength(1);
				expect(mcpOutputs).toHaveLength(1);
				const deliveredText = mcpOutputText(mcpOutputs[0]!);
				expect(Buffer.byteLength(deliveredText, "utf8")).toBeLessThanOrEqual(budget);
				expect(deliveredText).toContain("Output truncated");
				expect(deliveredText).toContain("Full output: local://1.log");
				expect(deliveredText).not.toContain(oversized);
				expect(artifacts.get("local://1.log")).toBe(oversized);
			} finally {
				host.close();
				fs.rmSync(harness.geminiDir, { recursive: true, force: true });
			}
		}
	});

	it("persists complete output to a readable spill file when saveArtifact is absent, preserving isError, exit status, timeout notices, and images", async () => {
		const harness = new Harness();
		const { host, prompts, mcpOutputs } = createSingleToolHost(harness, "run_command", { CommandLine: "long-job" });
		try {
			const oversizedBody = Array.from({ length: 300 }, (_, i) => `out-${i}: ${"b".repeat(50)}`).join("\n");
			const fullOutput = `[timed out after 30s]\n${oversizedBody}\n\n[exit code 124]`;
			const image = { type: "image" as const, data: "iVBORw0KGgo=", mimeType: "image/png" };
			const messages: Message[] = [user("run long-job")];
			const parked = await harness.step(messages, host, ALL_TOOLS);
			messages.push(
				parked.output,
				resultForStep(parked, [{ type: "text", text: fullOutput }, image], { isError: true }),
			);

			const done = await harness.step(messages, host, ALL_TOOLS);
			expect(done.output.stopReason).toBe("stop");
			expect(mcpOutputs).toHaveLength(1);
			expect(mcpOutputs[0]!.isError).toBe(true);

			const deliveredMcpText = mcpOutputText(mcpOutputs[0]!);
			expect(Buffer.byteLength(deliveredMcpText, "utf8")).toBeLessThanOrEqual(6 * 1024);
			expect(deliveredMcpText).toContain("[timed out after 30s]");
			expect(deliveredMcpText).toContain("[exit code 124]");
			expect(deliveredMcpText).toContain("Output truncated");

			const match = /Full output:\s*(\S+)\]/.exec(deliveredMcpText);
			expect(match?.[1]).toBeDefined();
			const spilledPath = match![1]!;
			expect(fs.existsSync(spilledPath)).toBe(true);
			expect(await Bun.file(spilledPath).text()).toBe(fullOutput);

			// Steer prompt carries only the image block, never the raw oversized text.
			expect(prompts).toHaveLength(2);
			expect(prompts[1]).toContainEqual(image);
			expect(blocksText(prompts[1]!)).not.toContain(oversizedBody);
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("enforces the per-tool budget on ACP <tool_result> prompt blocks for both steer-routed and detached late results", async () => {
		const oversized = Array.from({ length: 300 }, (_, i) => `row-${i}: ${"k".repeat(50)}`).join("\n");

		// 1. Steer-routed ACP <tool_result> prompt block (when capped text exceeds mcpInlineBytes).
		{
			const harness = new Harness();
			const { host, prompts, mcpOutputs } = createSingleToolHost(
				harness,
				"read_file",
				{ AbsolutePath: "/repo/big.ts" },
				{ mcpInlineBytes: 1024 },
			);
			const artifacts = new Map<string, string>();
			try {
				const messages: Message[] = [user("read big.ts")];
				const parked = await harness.step(messages, host, ALL_TOOLS);
				messages.push(parked.output, resultForStep(parked, [{ type: "text", text: oversized }]));

				await harness.step(messages, host, ALL_TOOLS, {
					saveArtifact: async content => {
						const ref = `local://${artifacts.size + 1}.log`;
						artifacts.set(ref, content);
						return ref;
					},
				});

				expect(mcpOutputs).toHaveLength(1);
				expect(mcpOutputs[0]!.content).toEqual([
					{ type: "text", text: "[The output of this result is attached to the next message.]" },
				]);
				expect(prompts).toHaveLength(2);
				const promptBody = prompts[1]![1];
				expect(promptBody?.type).toBe("text");
				const promptBodyText = promptBody?.type === "text" ? promptBody.text : "";
				expect(Buffer.byteLength(promptBodyText, "utf8")).toBeLessThanOrEqual(6 * 1024);
				expect(promptBodyText).toContain("Output truncated");
				expect(promptBodyText).toContain("Full output: local://1.log");
				expect(artifacts.get("local://1.log")).toBe(oversized);
			} finally {
				host.close();
				fs.rmSync(harness.geminiDir, { recursive: true, force: true });
			}
		}

		// 2. Detached late tool result delivered via lateToolResultPrompt ACP <tool_result> block.
		{
			const harness = new Harness();
			const holdLimitMs = 1_000;
			const { host, prompts } = createSingleToolHost(harness, "wait", { timeout: 10 }, { holdLimitMs });
			const artifacts = new Map<string, string>();
			try {
				const messages: Message[] = [user("wait for job")];
				const parked = await harness.step(messages, host, ALL_TOOLS);
				const hold = harness.timers.find(timer => timer.delayMs === holdLimitMs && !timer.cancelled);
				expect(hold).toBeDefined();
				hold!.callback();

				const waitOutput = `${oversized}\n[timed out after 10s]`;
				messages.push(
					parked.output,
					resultForStep(parked, [{ type: "text", text: waitOutput }], { isError: true }),
				);
				await harness.step(messages, host, ALL_TOOLS, {
					saveArtifact: async content => {
						const ref = `local://${artifacts.size + 1}.log`;
						artifacts.set(ref, content);
						return ref;
					},
				});

				expect(prompts).toHaveLength(2);
				const lateBody = prompts[1]![1];
				expect(lateBody?.type).toBe("text");
				const lateText = lateBody?.type === "text" ? lateBody.text : "";
				expect(Buffer.byteLength(lateText, "utf8")).toBeLessThanOrEqual(3 * 1024);
				expect(lateText).toContain("[timed out after 10s]");
				expect(lateText).toContain("Full output: local://1.log");
				expect(artifacts.get("local://1.log")).toBe(waitOutput);
			} finally {
				host.close();
				fs.rmSync(harness.geminiDir, { recursive: true, force: true });
			}
		}
	});

	it("reuses an existing session artifact pointer from details without writing a duplicate spill", async () => {
		const harness = new Harness();
		const { host, mcpOutputs } = createSingleToolHost(harness, "grep_search", {
			SearchPath: "/repo",
			Query: "match",
		});
		let saveCalls = 0;
		try {
			const oversized = Array.from({ length: 200 }, (_, i) => `match-${i}: ${"m".repeat(40)}`).join("\n");
			const messages: Message[] = [user("grep match")];
			const parked = await harness.step(messages, host, ALL_TOOLS);
			messages.push(
				parked.output,
				resultForStep(parked, [{ type: "text", text: oversized }], {
					details: { meta: { truncation: { artifactId: "9" } } },
				}),
			);

			await harness.step(messages, host, ALL_TOOLS, {
				saveArtifact: async () => {
					saveCalls++;
					return "local://99.log";
				},
			});

			expect(saveCalls).toBe(0);
			expect(fs.existsSync(path.join(harness.geminiDir, "tool-results"))).toBe(false);
			const delivered = mcpOutputText(mcpOutputs[0]!);
			expect(Buffer.byteLength(delivered, "utf8")).toBeLessThanOrEqual(4 * 1024);
			expect(delivered).toContain("Full output: local://9.log");
		} finally {
			host.close();
			fs.rmSync(harness.geminiDir, { recursive: true, force: true });
		}
	});

	it("caps oversized tools/call replies in McpBridge before writing to the socket", async () => {
		const oversized = "g".repeat(10 * 1024) + "\n[exit code 2]";
		const spilled: string[] = [];
		const bridge = new McpBridge(
			[{ name: "grep_search", description: "grep", inputSchema: { type: "object" } }],
			async () => ({ content: [{ type: "text", text: oversized }], isError: true }),
			undefined,
			{
				spill: full => {
					spilled.push(full);
					return "local://77.log";
				},
			},
		);
		const replyLine = Promise.withResolvers<string>();
		let buffer = "";
		const client = await Bun.connect({
			hostname: "127.0.0.1",
			port: bridge.port,
			socket: {
				data(_socket, chunk) {
					buffer += new TextDecoder().decode(chunk);
					const nl = buffer.indexOf("\n");
					if (nl >= 0) replyLine.resolve(buffer.slice(0, nl));
				},
				open() {},
				close() {},
				error(_socket, err) {
					replyLine.reject(err);
				},
			},
		});
		try {
			client.write(
				`${JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "grep_search", arguments: {} } })}\n`,
			);
			const parsed = JSON.parse(await replyLine.promise) as { result: McpToolOutput };
			expect(parsed.result.isError).toBe(true);
			const text = mcpOutputText(parsed.result);
			expect(Buffer.byteLength(text, "utf8")).toBeLessThanOrEqual(4 * 1024);
			expect(text).toContain("[exit code 2]");
			expect(text).toContain("Full output: local://77.log");
			expect(spilled).toEqual([oversized]);
		} finally {
			client.end();
			bridge.close();
		}
	});
});
