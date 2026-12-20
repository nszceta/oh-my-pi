import { afterEach, describe, expect, it, vi } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { Agent, type AgentMessage, type AgentTool, type StreamFn } from "@oh-my-pi/pi-agent-core";
import {
	calculateContextTokens,
	type CompactionSettings,
	resolveThresholdTokens,
	shouldCompact,
} from "@oh-my-pi/pi-agent-core/compaction";
import type { AssistantMessage, Model } from "@oh-my-pi/pi-ai";
import * as AIError from "@oh-my-pi/pi-ai/error";
import {
	type AgyConnection,
	AgyHost,
	type AgyTransport,
	type AgyTransportOptions,
} from "@oh-my-pi/pi-ai/providers/antigravity-cli/host";
import type { McpToolOutput } from "@oh-my-pi/pi-ai/providers/antigravity-cli/mcp-bridge";
import { StepWriter } from "@oh-my-pi/pi-ai/providers/antigravity-cli/step-writer";
import { AssistantMessageEventStream } from "@oh-my-pi/pi-ai/utils/event-stream";
import { getBundledModel } from "@oh-my-pi/pi-catalog/models";
import type { ContentBlock, PromptResponse } from "@oh-my-pi/pi-utils/acp";
import { Type } from "@sinclair/typebox";

const NEON_MODEL = getBundledModel("antigravity-cli", "gemini-4-neon") as Model<"antigravity-acp">;
const NEON_CONTEXT_WINDOW = NEON_MODEL.contextWindow ?? 0;

/** Exact resolved CompactionSettings for `compaction.modelThresholds["antigravity-cli/gemini-4-neon"] = "f400000"`. */
const F400K_SETTINGS: CompactionSettings = {
	enabled: true,
	thresholdPercent: -1,
	thresholdTokens: 400_000,
	keepRecentTokens: 20_000,
	midTurnEnabled: true,
};

interface TurnObservation {
	stopReason: AssistantMessage["stopReason"];
	contextTokens: number;
	totalTokens: number;
	shouldCompact: boolean;
}

class StubTransport implements AgyTransport {
	readonly connection: AgyConnection;
	readonly exited = Promise.withResolvers<number>().promise;
	closed = false;

	constructor(connection: AgyConnection) {
		this.connection = connection;
	}

	close(): void {
		this.closed = true;
	}
}

const READ_PARAMS = Type.Object({ path: Type.String() });

function makeReadTool(reads: string[]): AgentTool<typeof READ_PARAMS> {
	return {
		name: "read",
		label: "Read",
		description: "Read a file",
		parameters: READ_PARAMS,
		execute: async (_id, params) => {
			reads.push(params.path);
			return { content: [{ type: "text", text: `contents of ${params.path}` }], details: {} };
		},
	};
}

function createHostStreamFn(host: AgyHost, geminiDir: string): StreamFn {
	return (model, context, options) => {
		const stream = new AssistantMessageEventStream();
		const writer = new StepWriter(model, stream);
		void host.step(model, context, { geminiDir, signal: options?.signal }, writer).catch(async error => {
			if (!writer.done) {
				writer.fail(
					await AIError.finalize(error, {
						api: model.api,
						provider: model.provider,
						model: model.id,
						signal: options?.signal,
					}),
				);
			}
		});
		return stream;
	};
}

describe("antigravity-acp f400000 compaction boundary", () => {
	afterEach(() => {
		vi.restoreAllMocks();
	});

	it("bounds MCP tool-loop turns at f400000 via usage_update on parked toolUse and resets the ACP session after mid-turn compaction", async () => {
		expect(NEON_MODEL.api).toBe("antigravity-acp");
		expect(NEON_CONTEXT_WINDOW).toBe(1_048_576);
		expect(resolveThresholdTokens(NEON_CONTEXT_WINDOW, F400K_SETTINGS)).toBe(400_000);

		const geminiDir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-f400k-mcp-"));
		const sessions: string[] = [];
		const cancelledSessions: string[] = [];
		const promptsBySession: Array<{ sessionId: string; blocks: ContentBlock[] }> = [];
		const mcpOutcomes: McpToolOutput[] = [];
		const reads: string[] = [];
		const observations: TurnObservation[] = [];

		const host = new AgyHost({
			startTransport: (options: AgyTransportOptions): Promise<AgyTransport> => {
				const cancelled = new Map<string, PromiseWithResolvers<void>>();
				const connection = {
					signal: new AbortController().signal,
					initialize: async () => ({ protocolVersion: 1 }),
					newSession: async () => {
						const sessionId = crypto.randomUUID();
						sessions.push(sessionId);
						cancelled.set(sessionId, Promise.withResolvers<void>());
						return { sessionId, configOptions: [] };
					},
					loadSession: async () => ({ configOptions: [] }),
					closeSession: async () => ({}),
					setSessionConfigOption: async () => ({ configOptions: [] }),
					cancel: async (params: { sessionId: string }) => {
						cancelledSessions.push(params.sessionId);
						cancelled.get(params.sessionId)?.resolve();
						return {};
					},
					prompt: async (params: { sessionId: string; prompt: ContentBlock[] }): Promise<PromptResponse> => {
						promptsBySession.push({ sessionId: params.sessionId, blocks: params.prompt });
						const cancelGate = cancelled.get(params.sessionId)!.promise;

						if (params.sessionId === sessions[0]) {
							// Step 1 inside ACP prompt: 395k context (< 400k) -> parks on MCP read_file.
							options.onUpdate({
								sessionId: params.sessionId,
								update: { sessionUpdate: "usage_update", used: 395_000, size: NEON_CONTEXT_WINDOW },
							});
							options.onUpdate({
								sessionId: params.sessionId,
								update: { sessionUpdate: "tool_call", toolCallId: "t1", title: "mcp_ide-tools_read_file" },
							});
							const first = await Promise.race([
								options.onCall("read_file", { AbsolutePath: "/tmp/a.txt" }, params.sessionId),
								cancelGate.then(() => undefined),
							]);
							if (!first) return { stopReason: "cancelled" };
							mcpOutcomes.push(first);

							// Step 2 inside the same ACP prompt: 410k context (> 400k) -> parks on MCP read_file.
							options.onUpdate({
								sessionId: params.sessionId,
								update: { sessionUpdate: "usage_update", used: 410_000, size: NEON_CONTEXT_WINDOW },
							});
							options.onUpdate({
								sessionId: params.sessionId,
								update: { sessionUpdate: "tool_call", toolCallId: "t2", title: "mcp_ide-tools_read_file" },
							});
							const second = await Promise.race([
								options.onCall("read_file", { AbsolutePath: "/tmp/b.txt" }, params.sessionId),
								cancelGate.then(() => undefined),
							]);
							if (!second) return { stopReason: "cancelled" };
							mcpOutcomes.push(second);
							return { stopReason: "end_turn" };
						}

						// Post-compaction fresh ACP session runs with reduced context.
						options.onUpdate({
							sessionId: params.sessionId,
							update: { sessionUpdate: "usage_update", used: 42_000, size: NEON_CONTEXT_WINDOW },
						});
						options.onUpdate({
							sessionId: params.sessionId,
							update: {
								sessionUpdate: "agent_message_chunk",
								content: { type: "text", text: "completed after compaction" },
							},
						});
						return {
							stopReason: "end_turn",
							usage: {
								inputTokens: 41_500,
								outputTokens: 500,
								cachedReadTokens: 0,
								totalTokens: 42_000,
							},
						};
					},
				} as unknown as AgyConnection;
				return Promise.resolve(new StubTransport(connection));
			},
		});

		try {
			const agent = new Agent({
				initialState: {
					model: NEON_MODEL,
					systemPrompt: ["Test"],
					tools: [makeReadTool(reads)],
					messages: [],
				},
				streamFn: createHostStreamFn(host, geminiDir),
			});

			// Mirrors SessionMaintenance.maintainContextMidRun on omp's onTurnEnd boundary.
			agent.setOnTurnEnd((activeMessages, _signal, context) => {
				const msg = context?.message;
				if (!msg || msg.role !== "assistant") return;
				const contextTokens = calculateContextTokens(msg.usage);
				const triggers = shouldCompact(contextTokens, NEON_CONTEXT_WINDOW, F400K_SETTINGS);
				observations.push({
					stopReason: msg.stopReason,
					contextTokens,
					totalTokens: msg.usage.totalTokens,
					shouldCompact: triggers,
				});
				if (context.willContinue && triggers) {
					const compacted: AgentMessage = {
						role: "user",
						content: "Compacted handoff summary after crossing f400000.",
						timestamp: Date.now(),
					};
					activeMessages.splice(0, activeMessages.length, compacted);
				}
			});

			await agent.prompt("inspect files");

			// Step 1 (395k) stayed in the same ACP session; Step 2 (410k, totalTokens=0 on parked toolUse)
			// tripped f400000 at onTurnEnd and caused AgyHost to cancel session 1 and open session 2.
			expect(observations).toEqual([
				{ stopReason: "toolUse", contextTokens: 395_000, totalTokens: 0, shouldCompact: false },
				{ stopReason: "toolUse", contextTokens: 410_000, totalTokens: 0, shouldCompact: true },
				{ stopReason: "stop", contextTokens: 42_000, totalTokens: 42_000, shouldCompact: false },
			]);
			expect(reads).toEqual(["/tmp/a.txt", "/tmp/b.txt"]);
			expect(sessions).toHaveLength(2);
			expect(cancelledSessions).toEqual([sessions[0]!]);
			expect(mcpOutcomes).toHaveLength(1);
			expect(mcpOutcomes[0]!.isError).not.toBe(true);
			expect(promptsBySession.map(entry => entry.sessionId)).toEqual([sessions[0]!, sessions[1]!]);
		} finally {
			host.close();
			fs.rmSync(geminiDir, { recursive: true, force: true });
		}
	});

	it("does not interrupt ACP-internal non-MCP tool loops that cross f400000 inside a single session/prompt", async () => {
		const geminiDir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-f400k-internal-"));
		const sessions: string[] = [];
		const cancelledSessions: string[] = [];
		const observations: TurnObservation[] = [];
		let onTurnEndCallsAt455k = -1;
		let onTurnEndCallsAt510k = -1;

		const host = new AgyHost({
			startTransport: (options: AgyTransportOptions): Promise<AgyTransport> => {
				const connection = {
					signal: new AbortController().signal,
					initialize: async () => ({ protocolVersion: 1 }),
					newSession: async () => {
						const sessionId = crypto.randomUUID();
						sessions.push(sessionId);
						return { sessionId, configOptions: [] };
					},
					loadSession: async () => ({ configOptions: [] }),
					closeSession: async () => ({}),
					setSessionConfigOption: async () => ({ configOptions: [] }),
					cancel: async (params: { sessionId: string }) => {
						cancelledSessions.push(params.sessionId);
						return {};
					},
					prompt: async (params: { sessionId: string }): Promise<PromptResponse> => {
						// Internal non-MCP tool loop inside one ACP prompt: agy emits usage_update past 400k
						// without calling any IDE MCP tool, so AgyHost never yields to omp until end_turn.
						options.onUpdate({
							sessionId: params.sessionId,
							update: {
								sessionUpdate: "tool_call",
								toolCallId: "int-1",
								title: "invoke_subagent",
								kind: "other",
							},
						});
						options.onUpdate({
							sessionId: params.sessionId,
							update: { sessionUpdate: "usage_update", used: 380_000, size: NEON_CONTEXT_WINDOW },
						});

						options.onUpdate({
							sessionId: params.sessionId,
							update: { sessionUpdate: "tool_call", toolCallId: "int-2", title: "update_steps", kind: "think" },
						});
						options.onUpdate({
							sessionId: params.sessionId,
							update: { sessionUpdate: "usage_update", used: 455_000, size: NEON_CONTEXT_WINDOW },
						});
						await Promise.resolve();
						onTurnEndCallsAt455k = observations.length;

						options.onUpdate({
							sessionId: params.sessionId,
							update: {
								sessionUpdate: "tool_call",
								toolCallId: "int-3",
								title: "invoke_subagent",
								kind: "other",
							},
						});
						options.onUpdate({
							sessionId: params.sessionId,
							update: { sessionUpdate: "usage_update", used: 510_000, size: NEON_CONTEXT_WINDOW },
						});
						await Promise.resolve();
						onTurnEndCallsAt510k = observations.length;

						options.onUpdate({
							sessionId: params.sessionId,
							update: {
								sessionUpdate: "agent_message_chunk",
								content: { type: "text", text: "internal loop finished at 510k" },
							},
						});
						return {
							stopReason: "end_turn",
							usage: {
								inputTokens: 25_000,
								outputTokens: 4_000,
								cachedReadTokens: 481_000,
								totalTokens: 510_000,
							},
						};
					},
				} as unknown as AgyConnection;
				return Promise.resolve(new StubTransport(connection));
			},
		});

		try {
			const agent = new Agent({
				initialState: {
					model: NEON_MODEL,
					systemPrompt: ["Test"],
					tools: [makeReadTool([])],
					messages: [],
				},
				streamFn: createHostStreamFn(host, geminiDir),
			});

			agent.setOnTurnEnd((_messages, _signal, context) => {
				const msg = context?.message;
				if (!msg || msg.role !== "assistant") return;
				const contextTokens = calculateContextTokens(msg.usage);
				observations.push({
					stopReason: msg.stopReason,
					contextTokens,
					totalTokens: msg.usage.totalTokens,
					shouldCompact: shouldCompact(contextTokens, NEON_CONTEXT_WINDOW, F400K_SETTINGS),
				});
			});

			await agent.prompt("run internal agy loop");

			// Neither 455k nor 510k triggered omp compaction or ACP cancel mid-prompt;
			// shouldCompact only observes 510k after session/prompt returns end_turn.
			expect(onTurnEndCallsAt455k).toBe(0);
			expect(onTurnEndCallsAt510k).toBe(0);
			expect(cancelledSessions).toEqual([]);
			expect(sessions).toHaveLength(1);
			expect(observations).toEqual([
				{ stopReason: "stop", contextTokens: 510_000, totalTokens: 510_000, shouldCompact: true },
			]);
		} finally {
			host.close();
			fs.rmSync(geminiDir, { recursive: true, force: true });
		}
	});
});
