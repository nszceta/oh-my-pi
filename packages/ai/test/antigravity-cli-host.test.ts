import { Database } from "bun:sqlite";
import { describe, expect, it } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { isContextOverflow } from "@oh-my-pi/pi-ai/error";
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
import { maxReplayBytes, transcriptDigest } from "@oh-my-pi/pi-ai/providers/antigravity-cli/reconcile";
import { StepWriter } from "@oh-my-pi/pi-ai/providers/antigravity-cli/step-writer";
import { AssistantMessageEventStream } from "@oh-my-pi/pi-ai/utils/event-stream";
import type { McpToolOutput } from "@oh-my-pi/pi-ai/providers/antigravity-cli/mcp-bridge";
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
	const checkpoint = readConversationCheckpoint(geminiDir, sourceId, digest);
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
