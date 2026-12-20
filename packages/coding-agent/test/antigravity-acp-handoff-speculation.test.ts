import { afterEach, describe, expect, it, vi } from "bun:test";
import { Agent, type AgentMessage, type StreamFn } from "@oh-my-pi/pi-agent-core";
import * as compactionModule from "@oh-my-pi/pi-agent-core/compaction";
import type { AssistantMessage, Context, Model, SimpleStreamOptions, UserMessage } from "@oh-my-pi/pi-ai";
import { AssistantMessageEventStream } from "@oh-my-pi/pi-ai/utils/event-stream";
import { getBundledModel } from "@oh-my-pi/pi-catalog/models";
import type { ModelRegistry } from "@oh-my-pi/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import { SessionHandoff, type SessionHandoffHost } from "@oh-my-pi/pi-coding-agent/session/compaction/handoff";
import { SessionMaintenance, type SessionMaintenanceHost } from "@oh-my-pi/pi-coding-agent/session/session-maintenance";
import { SessionManager } from "@oh-my-pi/pi-coding-agent/session/session-manager";

const CONTEXT_WINDOW = 100_000;
const THRESHOLD = 50_000;
const SPECULATION_BAND_START = THRESHOLD - 8_192;
const HANDOFF_TEXT = "## Goal\nContinue from here";

const baseModel = getBundledModel("anthropic", "claude-sonnet-4-5")!;
const acpModel: Model = {
	...baseModel,
	id: "acp-live",
	api: "antigravity-acp",
	provider: "antigravity-cli",
	contextWindow: CONTEXT_WINDOW,
} as Model;
const altAcpModel: Model = { ...acpModel, id: "acp-other" };
const anthropicModel: Model = { ...baseModel, contextWindow: CONTEXT_WINDOW };

function userMessage(text: string): UserMessage {
	return { role: "user", content: [{ type: "text", text }], timestamp: Date.now() };
}

function assistantMessage(model: Model, text: string, extra: Partial<AssistantMessage> = {}): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "text", text }],
		api: model.api,
		provider: model.provider,
		model: model.id,
		stopReason: "stop",
		usage: {
			input: 10_000,
			output: 100,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 10_100,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		timestamp: Date.now(),
		...extra,
	};
}

function createFakeModelRegistry(available: Model[]): ModelRegistry {
	return {
		getAvailable: () => available,
		getApiKey: async () => "test-key",
		resolver: () => async () => "test-key",
	} as unknown as ModelRegistry;
}

afterEach(() => {
	vi.restoreAllMocks();
});

describe("SessionMaintenance antigravity-acp speculation skip", () => {
	function createMaintenance(model: Model, generateHandoffDocument: () => Promise<string>): SessionMaintenance {
		const sessionManager = SessionManager.inMemory();
		const text = "conversation ".repeat(8_000);
		sessionManager.appendMessage(userMessage(text));
		sessionManager.appendMessage(assistantMessage(model, "response ".repeat(8_000)));
		sessionManager.appendMessage(userMessage(text));
		sessionManager.appendMessage(assistantMessage(model, "final response"));

		const agent = new Agent({ initialState: { model, systemPrompt: ["Test"], tools: [], messages: [] } });
		const settings = Settings.isolated({
			"compaction.enabled": true,
			"compaction.asyncEnabled": true,
			"compaction.methodOrder": ["handoff", "soft"],
			"compaction.thresholdPercent": 50,
			"compaction.keepRecentTokens": 1,
			"compaction.autoContinue": false,
		});
		const fields: Record<string, unknown> = {
			agent,
			sessionManager,
			settings,
			modelRegistry: createFakeModelRegistry([model]),
			extensionRunner: undefined,
			sideStreamFn: async () => {
				throw new Error("unexpected sideStreamFn");
			},
			providerSessionState: new Map(),
			model: () => model,
			promptGeneration: () => 0,
			sessionId: () => sessionManager.getSessionId(),
			messages: () => agent.state.messages,
			baseSystemPrompt: () => ["Test"],
			planReferencePath: () => "",
			nonMessageTokenSource: () => ({}),
			emitSessionEvent: async () => undefined,
			persistTurnMessagesForMidRunCompaction: async () => false,
			buildDisplaySessionContext: () => sessionManager.buildSessionContext(),
			replaceMessagesFromSessionContext: (messages: AgentMessage[]) => agent.replaceMessages(messages),
			convertToLlmForSideRequest: (messages: AgentMessage[]) => messages,
			buildLiveProviderContext: async (): Promise<Context> => ({ messages: [] }),
			obfuscateTextForProvider: (value: string | undefined) => value,
			obfuscatePreparationForProvider: <T>(preparation: T) => preparation,
			generateHandoffDocument,
			findLastAssistantMessage: () => assistantMessage(model, "final response"),
		};
		const host = new Proxy(fields, {
			get: (target, key) => (typeof key !== "string" || key in target ? target[key as string] : () => undefined),
		}) as unknown as SessionMaintenanceHost;
		return new SessionMaintenance(host);
	}

	it("does not arm, defer, or bridge speculative compaction on antigravity-acp models", async () => {
		const generateHandoffDocument = vi.fn(async () => HANDOFF_TEXT);
		const maintenance = createMaintenance(acpModel, generateHandoffDocument);

		maintenance.maybeStartSpeculativeCompaction(SPECULATION_BAND_START, CONTEXT_WINDOW);
		await maintenance.speculationCompletion();
		expect(maintenance.speculationState).toBe("idle");

		expect(maintenance.deferThresholdCompactionToSpeculation(THRESHOLD, CONTEXT_WINDOW)).toBe(false);
		expect(maintenance.speculationState).toBe("idle");

		expect(maintenance.bridgeCompactionEstimate(THRESHOLD)).toBeUndefined();
		expect(await maintenance.startBridgeCompaction()).toBe("failed-unaccepted");
		expect(generateHandoffDocument).not.toHaveBeenCalled();
	});

	it("still arms speculative handoff compaction on non-ACP models and marks it speculative", async () => {
		const calls: Array<{ speculative?: boolean }> = [];
		const generateHandoffDocument = vi.fn(async (_instructions?: string, options?: { speculative?: boolean }) => {
			calls.push({ speculative: options?.speculative });
			return HANDOFF_TEXT;
		});
		const maintenance = createMaintenance(anthropicModel, generateHandoffDocument);

		maintenance.maybeStartSpeculativeCompaction(SPECULATION_BAND_START, CONTEXT_WINDOW);
		await maintenance.speculationCompletion();
		expect(maintenance.speculationState).toBe("armed");
		expect(calls).toEqual([{ speculative: true }]);
	});

	it("marks automatic threshold handoff compaction as a synchronous liveTurnBoundary", async () => {
		const calls: Array<{ autoTriggered?: boolean; liveTurnBoundary?: boolean; speculative?: boolean }> = [];
		const generateHandoffDocument = vi.fn(
			async (
				_instructions?: string,
				options?: { autoTriggered?: boolean; liveTurnBoundary?: boolean; speculative?: boolean },
			) => {
				calls.push({
					autoTriggered: options?.autoTriggered,
					liveTurnBoundary: options?.liveTurnBoundary,
					speculative: options?.speculative,
				});
				return HANDOFF_TEXT;
			},
		);
		const maintenance = createMaintenance(acpModel, generateHandoffDocument);

		await maintenance.runAutoCompaction("threshold", false, {
			phase: "mid_turn",
			triggerContextTokens: THRESHOLD,
		});

		expect(calls).toEqual([{ autoTriggered: true, liveTurnBoundary: true, speculative: undefined }]);
	});
});

describe("SessionHandoff antigravity-acp live session reuse", () => {
	function createHandoff(
		activeModel: Model,
		sideStreamFn: StreamFn,
		options: { isStreaming?: boolean; canReuseLiveSession?: (model: Model, sessionId: string) => boolean } = {},
	) {
		const sessionManager = SessionManager.inMemory();
		const sessionId = sessionManager.getSessionId();
		const agent = new Agent({
			initialState: {
				model: activeModel,
				systemPrompt: ["Test"],
				tools: [],
				messages: [userMessage("seed"), assistantMessage(activeModel, "seed reply")],
				...(options.isStreaming !== undefined ? { isStreaming: options.isStreaming } : {}),
			},
		});
		const settings = Settings.isolated({
			"compaction.handoffSaveToDisk": false,
			"compaction.handoffTimeoutSeconds": 0,
		});
		const releasedSessionIds: string[] = [];
		const host: SessionHandoffHost = {
			agent,
			sessionManager,
			settings,
			modelRegistry: createFakeModelRegistry([activeModel, altAcpModel, anthropicModel]),
			sideStreamFn,
			obfuscator: () => undefined,
			thinkingLevel: () => undefined,
			sessionId: () => sessionId,
			obfuscateTextForProvider: text => text,
			convertMessagesToLlm: async messages => compactionModule.defaultConvertToLlm(messages),
			sideRequestOptions: (_m, sid, req): SimpleStreamOptions => ({ ...req, sessionId: sid }),
			prepareConversationRequest: (_m, context, options) => ({ context, options }),
			releaseSideSession: sid => {
				releasedSessionIds.push(sid);
			},
			...(options.canReuseLiveSession ? { canReuseLiveSession: options.canReuseLiveSession } : {}),
		};
		return { handoff: new SessionHandoff(host), sessionId, releasedSessionIds };
	}

	function okStream(capturedSessionIds: Array<string | undefined>): StreamFn {
		return (requestModel, _context, options) => {
			capturedSessionIds.push(options?.sessionId);
			const stream = new AssistantMessageEventStream();
			const message = assistantMessage(requestModel, HANDOFF_TEXT);
			queueMicrotask(() => stream.push({ type: "done", reason: "stop", message }));
			return stream;
		};
	}

	it("reuses the live sessionId without releasing it for non-speculative antigravity-acp handoff on the active model", async () => {
		const capturedSessionIds: Array<string | undefined> = [];
		const { handoff, sessionId, releasedSessionIds } = createHandoff(acpModel, okStream(capturedSessionIds));

		const doc = await handoff.generateDocument(undefined, {
			model: acpModel,
			signal: new AbortController().signal,
		});

		expect(doc).toBe(HANDOFF_TEXT);
		expect(capturedSessionIds).toEqual([sessionId]);
		expect(releasedSessionIds).toEqual([]);
	});

	it("does not release the live sessionId when a live-reused antigravity-acp handoff fails", async () => {
		const capturedSessionIds: Array<string | undefined> = [];
		const failingStream: StreamFn = (requestModel, _context, options) => {
			capturedSessionIds.push(options?.sessionId);
			const stream = new AssistantMessageEventStream();
			const error = assistantMessage(requestModel, "", { stopReason: "error", errorMessage: "boom" });
			queueMicrotask(() => stream.push({ type: "error", reason: "error", error }));
			return stream;
		};
		const { handoff, sessionId, releasedSessionIds } = createHandoff(acpModel, failingStream);

		await expect(
			handoff.generateDocument(undefined, {
				model: acpModel,
				signal: new AbortController().signal,
			}),
		).rejects.toThrow("boom");
		expect(capturedSessionIds).toEqual([sessionId]);
		expect(releasedSessionIds).toEqual([]);
	});

	it("isolates explicit-snapshot, speculative, different-model, and non-ACP handoffs onto :side: and releases them", async () => {
		const capturedSessionIds: Array<string | undefined> = [];
		const { handoff, sessionId, releasedSessionIds } = createHandoff(acpModel, okStream(capturedSessionIds));
		const signal = new AbortController().signal;

		await handoff.generateDocument(undefined, {
			model: acpModel,
			signal,
			messages: [userMessage("snapshot")],
		});
		await handoff.generateDocument(undefined, {
			model: acpModel,
			signal,
			speculative: true,
		});
		await handoff.generateDocument(undefined, {
			model: altAcpModel,
			signal,
		});
		await handoff.generateDocument(undefined, {
			model: anthropicModel,
			signal,
		});

		expect(capturedSessionIds).toHaveLength(4);
		for (const sid of capturedSessionIds) {
			expect(sid).toMatch(new RegExp(`^${sessionId}:side:`));
		}
		expect(releasedSessionIds).toEqual(capturedSessionIds as string[]);
	});

	it("reuses the live sessionId at a synchronous turn boundary even while agent.state.isStreaming is true", async () => {
		const capturedSessionIds: Array<string | undefined> = [];
		const canReuse = vi.fn(() => true);
		const { handoff, sessionId, releasedSessionIds } = createHandoff(acpModel, okStream(capturedSessionIds), {
			isStreaming: true,
			canReuseLiveSession: canReuse,
		});

		const doc = await handoff.generateDocument(undefined, {
			model: acpModel,
			autoTriggered: true,
			liveTurnBoundary: true,
			signal: new AbortController().signal,
		});

		expect(doc).toBe(HANDOFF_TEXT);
		expect(capturedSessionIds).toEqual([sessionId]);
		expect(releasedSessionIds).toEqual([]);
		expect(canReuse).toHaveBeenCalledWith(acpModel, sessionId);
	});

	it("isolates onto :side: while streaming without liveTurnBoundary, when host cannot reuse, or when speculative", async () => {
		const capturedSessionIds: Array<string | undefined> = [];
		const signal = new AbortController().signal;

		const streamingNoBoundary = createHandoff(acpModel, okStream(capturedSessionIds), {
			isStreaming: true,
			canReuseLiveSession: () => true,
		});
		await streamingNoBoundary.handoff.generateDocument(undefined, {
			model: acpModel,
			signal,
		});

		const queuedSiblings = createHandoff(acpModel, okStream(capturedSessionIds), {
			isStreaming: true,
			canReuseLiveSession: () => false,
		});
		await queuedSiblings.handoff.generateDocument(undefined, {
			model: acpModel,
			autoTriggered: true,
			liveTurnBoundary: true,
			signal,
		});

		const speculativeAtBoundary = createHandoff(acpModel, okStream(capturedSessionIds), {
			isStreaming: true,
			canReuseLiveSession: () => true,
		});
		await speculativeAtBoundary.handoff.generateDocument(undefined, {
			model: acpModel,
			speculative: true,
			liveTurnBoundary: true,
			signal,
		});

		expect(capturedSessionIds).toHaveLength(3);
		expect(capturedSessionIds[0]).toMatch(new RegExp(`^${streamingNoBoundary.sessionId}:side:`));
		expect(capturedSessionIds[1]).toMatch(new RegExp(`^${queuedSiblings.sessionId}:side:`));
		expect(capturedSessionIds[2]).toMatch(new RegExp(`^${speculativeAtBoundary.sessionId}:side:`));
		expect(streamingNoBoundary.releasedSessionIds).toEqual([capturedSessionIds[0]!]);
		expect(queuedSiblings.releasedSessionIds).toEqual([capturedSessionIds[1]!]);
		expect(speculativeAtBoundary.releasedSessionIds).toEqual([capturedSessionIds[2]!]);
	});
});
