/**
 * One stateful agy ACP conversation across omp's per-step stream calls.
 * MCP tool calls park between steps. A deadline cancels and drains the ACP
 * prompt before releasing its MCP response; the actual late result is sent
 * only in a subsequent prompt. Failed drains kill the process and reseed.
 */
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { $which, isEnoent, isRecord, logger, prompt, stableStringifyJson } from "@oh-my-pi/pi-utils";
import {
	type ContentBlock,
	type ClientSideConnection,
	type InitializeResponse,
	type PromptResponse,
	RequestError,
	type SessionConfigOption,
	type SessionNotification,
	type Usage as AgyUsage,
} from "@oh-my-pi/pi-utils/acp";
import { ProviderHttpError } from "../../error/classes";
import type {
	AntigravityCliCheckpoint,
	AntigravityCliToolCall,
	Context,
	Message,
	Model,
	ProviderSessionState,
	ToolCall,
	ToolResultMessage,
} from "../../types";
import { type JsonSchemaValidationResult, validateJsonSchemaValue } from "../../utils/schema/json-schema-validator";
import { type AgyAcpProcess, FINAL_NOTICE, quotaNotice, rateLimitError, spawnAgyAcp } from "./acp";
import instructionsTemplate from "./instructions.md" with { type: "text" };
import nativeToolTemplate from "./native-tool.md" with { type: "text" };
import noToolsTemplate from "./no-tools.md" with { type: "text" };
import { resolveAgyBinary } from "./binary";
import {
	appendLedger,
	type ConversationRestoreInfo,
	conversationStorePath,
	deleteConversation,
	forkConversation,
	inspectConversationRestore,
	locateConversation,
	readConversationCheckpoint,
	readLedger,
	truncateConversationInPlace,
} from "./conversation-store";
import {
	type McpCallHandler,
	McpBridge,
	type McpToolDefinition,
	type McpToolOutput,
	TOOL_UNAVAILABLE,
} from "./mcp-bridge";
import {
	chunkInputBlocks,
	inputBlocks,
	inspectToolResultForBudget,
	type Ledger,
	lateToolResultPrompt,
	latestConversationId,
	ledgerEntries,
	maxReplayBytes,
	planTurn,
	replayPrompts,
	toolResultDelivery,
	transcriptDigest,
} from "./reconcile";
import type { StepWriter } from "./step-writer";
import { type BridgedTool, bridgeTools, toolAliases } from "./tools";

// Native tool kinds that touch the workspace; inside the box they cannot reach it.
const WORKSPACE_KINDS: Record<string, true> = {
	read: true,
	edit: true,
	delete: true,
	move: true,
	search: true,
	execute: true,
};
const STARTUP_TIMEOUT_MS = 60_000;
const ANNOUNCEMENT_TIMEOUT_MS = 2_000;
// Leave enough time to force-stop a process that never acknowledges cancellation.
const HOLD_LIMIT_MS = 165_000;
const CANCEL_TIMEOUT_MS = 5_000;
// agy accepts a steer by settling its in-flight prompt, which waits out the whole model call.
const STEER_TIMEOUT_MS = 120_000;
// An idle, turn-free ACP process can always be relaunched and reload its disk history.
const IDLE_STOP_MS = 10 * 60_000;
const MCP_TOOL_NAME = /\bmcp_ide-tools_(\S+)/;
// agy <1.5.14 streams its own retry attempts as a line of agent text; anchored so prose mentioning an API error stays text.
const RETRY_NOTICE = /(?:^|\n)[^\S\n]*(?:⚠\uFE0F?[^\S\n]*)?API error \(attempt \d+\):[^\S\n]*([^\n]+)/;
// A trailing warning line, withheld until the turn either continues or ends on it.
const TRAILING_WARNING = /(?<=^|\n)[^\S\n]*⚠[^\n]*\s*$/;
const AUTH_EXPIRED = /\boauth2: token expired\b|\bUNAUTHENTICATED\b|\bcode 401\b/;
const CONTEXT_OVERFLOW = /\bmaxMessageTokens must be positive\b/i;
const NOTICE_MARK = /^[^\S\n]*(?:⚠\uFE0F?[^\S\n]*)?/;
const NOTICE_HEAD = "API error (attempt ";
const NOTICE_ATTEMPT = /^\d*$|^\d+\)(?::.*)?$/;

/** Per-step request settings. */
export interface AgyStepOptions {
	/** Account-scoped agy configuration and conversation directory; a session's conversation follows it. */
	geminiDir: string;
	/** Stable caller session id used to distinguish same-session resumes from cross-session forks. */
	sessionId?: string;
	cwd?: string;
	reasoning?: string;
	signal?: AbortSignal;
	/** Non-secret credential revision; a changed revision restarts agy's native token cache. */
	credentialVersion?: string;
	/**
	 * Run agy inside bwrap so its own tools cannot reach the workspace (Linux only; default on).
	 * When bwrap is missing or cannot start here, agy runs unsandboxed with a logged warning.
	 */
	sandbox?: boolean;
	/**
	 * Persist oversized tool-result text into the session's artifact store and return a recoverable
	 * reference (e.g. `local://N.log`). When omitted or unavailable, the host spills to a file under
	 * `geminiDir` so complete output is never discarded.
	 */
	saveArtifact?: (content: string) => Promise<string | undefined>;
}

/** ACP operations required by the host; injectable without module or environment mutation. */
export type AgyConnection = Pick<
	ClientSideConnection,
	| "initialize"
	| "newSession"
	| "loadSession"
	| "closeSession"
	| "setSessionConfigOption"
	| "prompt"
	| "cancel"
	| "signal"
> &
	Partial<Pick<ClientSideConnection, "unstable_forkSession">>;

/** Owned process/connection resources. close must terminate the transport and is idempotent. */
export interface AgyTransport {
	connection: AgyConnection;
	exited: Promise<number>;
	close(): void;
	/** Tail of the process's stderr for error messages; absent on test transports. */
	stderr?(): string;
}

/** Arguments for the production transport or an isolated test transport. */
export interface AgyTransportOptions {
	geminiDir: string;
	cwd: string;
	sandbox: boolean;
	tools: readonly McpToolDefinition[];
	signal: AbortSignal;
	onCall: McpCallHandler;
	onUpdate(notification: SessionNotification): void;
}

/** A scheduled host deadline; cancellation must be idempotent. */
export interface AgyTimer {
	cancel(): void;
}

/** Clock seam keeps lifecycle tests isolated from global timers. */
export type AgyScheduler = (delayMs: number, callback: () => void) => AgyTimer;

/** Dependency seam for deterministic ACP lifecycle tests, not an alternative inference API. */
export interface AgyHostOptions {
	startTransport?: (options: AgyTransportOptions) => Promise<AgyTransport>;
	holdLimitMs?: number;
	cancelTimeoutMs?: number;
	/**
	 * How long a steering prompt may wait for agy to settle its in-flight prompt; accepting a
	 * steer waits out the entire previous model call. Independent of the parked tool's hold
	 * limit: the hold-limit expiry timer is cancelled before the steer is sent, so it cannot
	 * backstop this wait.
	 */
	steerTimeoutMs?: number;
	announcementTimeoutMs?: number;
	startupTimeoutMs?: number;
	/** Stop an idle, turn-free ACP process after this long; disk history reloads on the next turn. */
	idleStopMs?: number;
	schedule?: AgyScheduler;
	/** Per-prompt UTF-8 byte ceiling override for chunked replay tests. */
	chunkBytes?: number;
	/** Per-tool UTF-8 byte budget overrides for tool results delivered to agy. */
	toolResultBudgets?: Readonly<Record<string, number>>;
	/** Override the MCP inline threshold before routing text to ACP `<tool_result>` prompt blocks. */
	mcpInlineBytes?: number;
}

interface AgyProcess extends AgyTransport {
	token: object;
	toolsKey: string;
	credentialVersion?: string;
	tools: ReadonlyMap<string, BridgedTool>;
	/** Appended to agy's system prompt for every session this process opens or loads. */
	instructions: string;
	/** Hash of `instructions` bound to the currently active conversation. */
	instructionsKey: string;
	/** agy-named tools that replace agy's own workspace tools. */
	workspaceTools: string[];
	/** True when `initialize` advertised `sessionCapabilities.fork` and the connection supports it. */
	supportsFork: boolean;
	cwd: string;
	onClosed(): void;
}

interface Conversation {
	id: string;
	loaded: boolean;
	/** Account directory where this host actively loaded or created the conversation. */
	geminiDir?: string;
	/** omp model id the conversation was last configured for. */
	model?: string;
	/** `model` value last sent to agy; differs from `model` for effort-suffixed rosters. */
	agyModel?: string;
	/** `model` values agy advertises; undefined when it reported none. */
	agyModels?: string[];
	effort?: string;
	defaultEffort?: string;
	requestedEffort?: string;
}

interface ActiveStep {
	writer: StepWriter;
	messages: readonly Message[];
	sessionId?: string;
	done: PromiseWithResolvers<void>;
	interrupted: PromiseWithResolvers<never>;
	controller: AbortController;
	aborted: boolean;
	/** The step's prompt or tool result reached agy, so agy holds every message in `messages`. */
	delivered: boolean;
	/** A user interrupt is cancelling agy's turn while keeping its conversation. */
	interrupting: boolean;
	/** agy was already told to use the workspace tools during this step. */
	redirected: boolean;
	/** Leading chunks of an oversized replay or input are being acknowledged before the live turn. */
	seeding: boolean;
}

interface PendingCall {
	/** omp's form of the call; `name` and `agyCall` keep agy's. */
	call: ToolCall;
	/** Tool name agy called. */
	name: string;
	/** The call as agy made it, when omp runs it under another tool or argument shape. */
	agyCall?: AntigravityCliToolCall;
	/** Meaningful once the call is the host's parked call; queued siblings stay `parked`. */
	state: "parked" | "cancelling" | "detached";
	settle(output: McpToolOutput): void;
	/** Armed when agy issued the call, since agy's MCP deadline runs from then. */
	expiry: AgyTimer;
	/** The hold limit passed while the call waited behind a parked sibling. */
	expired?: boolean;
	drain?: Promise<void>;
}

interface Turn {
	conversationId: string;
	/** omp model id the prompt ran on. */
	modelId: string;
	response: PromiseWithResolvers<PromptResponse>;
	stopped: PromiseWithResolvers<never>;
	cancelling: boolean;
	cancellation?: Promise<void>;
}

/** Owns one ACP process and its live ledger; callers must retain it between tool steps. */
export class AgyHost implements ProviderSessionState {
	#geminiDir = "";
	readonly #options: Required<Omit<AgyHostOptions, "chunkBytes" | "toolResultBudgets" | "mcpInlineBytes">> &
		Pick<AgyHostOptions, "chunkBytes" | "toolResultBudgets" | "mcpInlineBytes">;
	/** Conversations this host created, by the account directory holding them. */
	readonly #ownedConversations = new Map<string, string>();
	readonly #exits = new Set<Promise<number>>();
	#process: AgyProcess | undefined;
	#conversation: Conversation | undefined;
	#ledger: Ledger | undefined;
	/** Ledger entries already recorded on disk for a conversation. */
	#recorded: { conversationId: string; entries: number } | undefined;
	#pending: PendingCall | undefined;
	/** Sibling calls from the parked call's model response, in agy's order; omp receives each as its own step. */
	readonly #queued: PendingCall[] = [];
	#step: ActiveStep | undefined;
	#turn: Turn | undefined;
	readonly #turns = new Set<Turn>();
	#loading: object | undefined;
	#idleStop: AgyTimer | undefined;
	#contextTokens = 0;
	/** Cancellation of a user-interrupted turn; the next request waits for it. */
	#interruption: Promise<void> | undefined;

	/**
	 * Token totals agy reported at the end of prompts that no step has published yet: a prompt
	 * cancelled when its parked call detaches, or ended by a steering prompt, still bills its model calls.
	 * Only a step of the same conversation and model publishes them.
	 */
	#unreportedUsage: UnreportedUsage | undefined;
	/** Trailing line of streamed text withheld because it may still become a quota retry notice. */
	#held: { kind: "text" | "thinking"; text: string } | undefined;
	#announced = new Map<string, number>();
	/** Calls that ran before their announcement; each late announcement is absorbed instead of credited to a later call. */
	#unannounced = new Map<string, number>();
	#announcementWaiters = new Set<{ name: string; finish(announced: boolean): void }>();

	constructor(options: AgyHostOptions = {}) {
		this.#options = {
			startTransport: options.startTransport ?? startTransport,
			holdLimitMs: options.holdLimitMs ?? HOLD_LIMIT_MS,
			cancelTimeoutMs: options.cancelTimeoutMs ?? CANCEL_TIMEOUT_MS,
			steerTimeoutMs: options.steerTimeoutMs ?? STEER_TIMEOUT_MS,
			announcementTimeoutMs: options.announcementTimeoutMs ?? ANNOUNCEMENT_TIMEOUT_MS,
			startupTimeoutMs: options.startupTimeoutMs ?? STARTUP_TIMEOUT_MS,
			idleStopMs: options.idleStopMs ?? IDLE_STOP_MS,
			schedule: options.schedule ?? scheduleTimer,
			chunkBytes: options.chunkBytes,
			toolResultBudgets: options.toolResultBudgets,
			mcpInlineBytes: options.mcpInlineBytes,
		};
		if (
			this.#options.holdLimitMs <= 0 ||
			this.#options.cancelTimeoutMs <= 0 ||
			this.#options.steerTimeoutMs <= 0 ||
			this.#options.holdLimitMs + this.#options.cancelTimeoutMs >= 180_000
		) {
			throw new Error("Antigravity CLI cancellation must finish before its 180s MCP deadline");
		}
	}

	/** Stable identity for retaining a host when a caller omitted providerSessionState. */
	get conversationId(): string | undefined {
		return this.#conversation?.id;
	}

	/** True while inference or an unresolved tool result still belongs to this host. */
	get hasPendingTurn(): boolean {
		return this.#turn !== undefined || this.#pending !== undefined || this.#step !== undefined;
	}

	/**
	 * True when no step is in flight, no interruption is draining, and no sibling tool calls are
	 * queued behind a parked call, so a synchronous turn-boundary side turn (e.g. handoff
	 * compaction) can resume this live conversation directly.
	 */
	get canAcceptLiveTurn(): boolean {
		return this.#step === undefined && this.#queued.length === 0 && this.#interruption === undefined;
	}

	/** True when this host has a live ACP process ready for reuse with matching MCP tools, cwd, and credentials. */
	matchesWarmProcess(cwd: string, toolsKey: string, credentialVersion?: string): boolean {
		const agy = this.#process;
		return (
			agy !== undefined &&
			!this.hasPendingTurn &&
			agy.cwd === cwd &&
			agy.toolsKey === toolsKey &&
			agy.credentialVersion === credentialVersion
		);
	}

	/** Fingerprint the current native prefix for session maintenance without starting the transport. */
	replayedDigests(): ReadonlySet<string> | undefined {
		if (!this.#conversation || !this.#ledger) return undefined;
		const digests = new Set<string>();
		for (const entry of this.#ledger.entries) digests.add(entry.turnDigest ?? entry.digest);
		return digests;
	}

	/** Emit one assistant step, parking at a tool call or finishing at the ACP turn end. */
	async step(model: Model, context: Context, options: AgyStepOptions, writer: StepWriter): Promise<void> {
		if (this.#step) throw new Error("Antigravity CLI is already running a request for this session");
		this.#cancelIdleStop();
		const step: ActiveStep = {
			writer,
			messages: context.messages,
			sessionId: options.sessionId,
			done: Promise.withResolvers<void>(),
			interrupted: Promise.withResolvers<never>(),
			controller: new AbortController(),
			aborted: false,
			delivered: false,
			interrupting: false,
			redirected: false,
			seeding: false,
		};
		step.done.promise.catch(() => undefined);
		step.interrupted.promise.catch(() => undefined);
		this.#step = step;
		// A new account directory also changes the credential, which restarts agy there.
		this.#geminiDir = options.geminiDir;
		const onAbort = () => {
			step.aborted = true;
			if (step.delivered && this.#turn && !this.#turn.cancelling && !this.#pending) this.#interrupt(step);
			else this.#fail(new Error("Request was aborted"));
		};
		options.signal?.addEventListener("abort", onAbort, { once: true });
		try {
			if (options.signal?.aborted) onAbort();
			step.controller.signal.throwIfAborted();
			if (this.#interruption) await this.#interruption;
			step.controller.signal.throwIfAborted();
			const cwd = options.cwd ?? process.cwd();
			const bridged = bridgeTools(context.tools ?? []);
			const instructions = prompt.render(instructionsTemplate, {
				instructions: (context.systemPrompt ?? []).join("\n\n"),
				aliases: toolAliases(bridged),
				noTools: bridged.length === 0,
			});
			const toolsKey = stableStringifyJson(bridged.map(tool => tool.definition));
			const instructionsKey = Bun.hash(instructions).toString(36);
			const agy = this.#process;
			const processMoves = !agy || agy.toolsKey !== toolsKey || agy.cwd !== cwd;
			const instructionsChanged = agy !== undefined && agy.instructionsKey !== instructionsKey;
			const credentialChanged = agy?.credentialVersion !== options.credentialVersion;
			const reattached = !this.#ledger && this.#reattach(context.messages);
			const ledger = this.#ledger;
			let plan = planTurn(context.messages, ledger);
			if (reattached && plan.kind === "resume") {
				// A failed prompt may have left its input in the store; a checkpoint at the ledger's end rewinds it exactly.
				const exact = planTurn(context.messages, undefined);
				if (exact.kind === "restore" && exact.replay.length === plan.input.length + (plan.toolResult ? 1 : 0)) {
					plan = exact;
				}
			}
			const parkedTurnMoves =
				this.#pending?.state !== "detached" &&
				this.#pending !== undefined &&
				(processMoves ||
					instructionsChanged ||
					this.#conversation?.model !== model.id ||
					this.#conversation.requestedEffort !== options.reasoning);
			// A loaded conversation owes a tool result only to its parked call; a reloaded one takes it late.
			if (
				plan.kind === "resume" &&
				(!this.#conversation ||
					instructionsChanged ||
					parkedTurnMoves ||
					(plan.toolResult && !this.#pending && this.#conversation.loaded))
			) {
				plan = planTurn(context.messages, undefined);
			}
			if (plan.kind !== "resume" && this.#conversation)
				logger.debug("Antigravity CLI is not continuing its live conversation", {
					plan: plan.kind,
					hasLedger: ledger !== undefined,
					ledgerCount: ledger?.entries.length,
					messages: context.messages.length,
					tailRoles: ledger
						? context.messages.slice(ledger.entries.length).map(message => message.role)
						: undefined,
					pending: this.#pending?.state,
					toolsChanged: this.#process?.toolsKey !== toolsKey || instructionsChanged,
					credentialChanged: this.#process?.credentialVersion !== options.credentialVersion,
					modelChanged: this.#conversation.model !== model.id,
					effortChanged: this.#conversation.requestedEffort !== options.reasoning,
				});
			if (plan.kind !== "resume") await this.#setup(this.#abandonTurn());
			if (!this.#process || processMoves || credentialChanged) {
				// A credential-only restart can load the same native conversation once its prompt settles.
				const pending = this.#pending;
				if (pending) {
					this.#detach(pending);
					if (pending.drain) await this.#setup(pending.drain);
				}
				await this.#startProcess(bridged, instructions, instructionsKey, toolsKey, cwd, step, options);
			} else {
				// Instructions ride on each session's `_meta`; updating them avoids respawning the ACP subprocess.
				this.#process.instructions = instructions;
				this.#process.instructionsKey = instructionsKey;
			}
			let loadId: string | undefined;
			let loadInPlace = false;
			let nativeForkId: string | undefined;
			if (plan.kind === "resume") {
				const conversation = this.#conversation;
				if (!conversation) throw new Error("Antigravity CLI conversation was lost");
				if (!conversation.loaded) {
					loadId = conversation.id;
					loadInPlace = conversation.geminiDir === this.#geminiDir;
				}
			} else if (plan.kind === "restore") {
				const { checkpoint, digest } = plan;
				let from: string | undefined;
				let restoreInfo: ConversationRestoreInfo | undefined;
				try {
					from = locateConversation(this.#geminiDir, plan.conversationId);
					if (!from) throw new Error("Antigravity CLI checkpoint store is missing");
					restoreInfo = inspectConversationRestore(
						from,
						plan.conversationId,
						checkpoint,
						digest,
						options.sessionId,
					);
				} catch (error) {
					logger.debug("Antigravity CLI checkpoint unavailable; replaying the supplied transcript", {
						error: error instanceof Error ? error.message : String(error),
					});
				}
				if (from && restoreInfo) {
					const inProcessOwned = this.#ownedConversations.get(plan.conversationId) === this.#geminiDir;
					const isOwnedSameAccount = from === this.#geminiDir && (inProcessOwned || restoreInfo.ownedBySession);
					if (isOwnedSameAccount && restoreInfo.state === "tip") {
						loadId = plan.conversationId;
						loadInPlace = true;
					} else if (isOwnedSameAccount && restoreInfo.state === "rewind" && restoreInfo.isLatestCheckpoint) {
						if (this.#conversation?.id === plan.conversationId && this.#conversation.loaded) {
							await this.#setup(this.#unloadConversation());
						}
						try {
							truncateConversationInPlace(from, plan.conversationId, { checkpoint, digest });
							this.#recorded = undefined;
							loadId = plan.conversationId;
							loadInPlace = true;
						} catch (error) {
							logger.debug("Antigravity CLI in-place rewind failed; falling back to fork", {
								error: error instanceof Error ? error.message : String(error),
							});
						}
					} else if (restoreInfo.state === "tip" && from === this.#geminiDir && this.#process?.supportsFork) {
						// Native session/fork reads the source store from the process's own account directory.
						nativeForkId = plan.conversationId;
					}
					if (!loadId && !nativeForkId) {
						try {
							loadId = this.#own(
								forkConversation(from, plan.conversationId, this.#geminiDir, { checkpoint, digest }),
							);
						} catch (error) {
							logger.debug("Antigravity CLI checkpoint unavailable; replaying the supplied transcript", {
								error: error instanceof Error ? error.message : String(error),
							});
						}
						if (!loadId) plan = { kind: "fresh", replay: [...context.messages] };
					}
				} else {
					plan = { kind: "fresh", replay: [...context.messages] };
				}
			}
			if (nativeForkId) {
				try {
					await this.#setup(this.#forkConversation(nativeForkId, cwd));
				} catch (error) {
					if (step.controller.signal.aborted) throw error;
					this.#stopProcess();
					await this.#startProcess(bridged, instructions, instructionsKey, toolsKey, cwd, step, options);
					plan = { kind: "fresh", replay: [...context.messages] };
				}
			} else if (loadId) {
				try {
					await this.#setup(this.#loadConversation(loadInPlace ? loadId : this.#claim(loadId), cwd));
				} catch (error) {
					if (step.controller.signal.aborted) throw error;
					// A store can outlive an incompatible native CLI version. Do not reuse a partial load.
					this.#stopProcess();
					await this.#startProcess(bridged, instructions, instructionsKey, toolsKey, cwd, step, options);
					plan = { kind: "fresh", replay: [...context.messages] };
				}
			}
			const replayOptions = {
				maxBytes: maxReplayBytes(model.contextWindow),
				...(this.#options.chunkBytes !== undefined ? { chunkBytes: this.#options.chunkBytes } : {}),
			};
			let replayChunks: ContentBlock[][] | undefined;
			if (plan.kind === "fresh") {
				replayChunks = replayPrompts(plan.replay, replayOptions);
				if (replayChunks.length === 0) throw new Error("Antigravity CLI has nothing new to send for this request");
				await this.#setup(this.#unloadConversation());
				const agy = this.#requireProcess();
				const created = await this.#setup(
					agy.connection.newSession({ cwd, mcpServers: [], _meta: instructionsMeta(agy.instructions) }),
				);
				conversationStorePath(this.#geminiDir, created.sessionId);
				this.#own(created.sessionId);
				this.#conversation = {
					id: created.sessionId,
					loaded: true,
					geminiDir: this.#geminiDir,
					agyModels: modelValues(created.configOptions),
					defaultEffort: thoughtLevel(created.configOptions),
				};
				this.#contextTokens = 0;
				this.#unreportedUsage = undefined;
			}
			await this.#setup(this.#configure(model, options.reasoning));
			step.controller.signal.throwIfAborted();
			if (plan.kind === "resume") {
				const pending = this.#pending;
				if (pending?.drain) await this.#setup(pending.drain);
				if (plan.toolResult && (!pending || pending.state === "detached")) {
					this.#releasePending();
					const lateName = pending?.name ?? agyToolName(context.messages, plan.toolResult);
					const artifactRef = await this.#resolveToolResultArtifactRef(plan.toolResult, lateName, options);
					step.controller.signal.throwIfAborted();
					const chunks = chunkInputBlocks(
						[
							...lateToolResultPrompt(plan.toolResult, lateName, {
								artifactRef,
								budgets: this.#options.toolResultBudgets,
							}),
							...plan.input.flatMap(inputBlocks),
						],
						replayOptions,
					);
					await this.#deliverPrompts(chunks, model.id, step);
				} else {
					pending?.expiry.cancel();
					const artifactRef =
						plan.toolResult && pending
							? await this.#resolveToolResultArtifactRef(plan.toolResult, pending.name, options)
							: undefined;
					step.controller.signal.throwIfAborted();
					const delivery =
						plan.toolResult && pending
							? toolResultDelivery(plan.toolResult, pending.name, {
									artifactRef,
									budgets: this.#options.toolResultBudgets,
									mcpInlineBytes: this.#options.mcpInlineBytes,
								})
							: undefined;
					const steer = [...(delivery?.prompt ?? []), ...plan.input.flatMap(inputBlocks)];
					if (steer.length > 0) {
						if (!pending && !this.#turn) {
							const chunks = chunkInputBlocks(steer, replayOptions);
							await this.#deliverPrompts(chunks, model.id, step);
						} else {
							const previous = this.#turn;
							this.#prompt(model.id, steer);
							// The old prompt settling proves agy accepted the steer before the held tool resumes.
							if (previous) await this.#awaitSteerAcceptance(previous);
						}
					}
					if (pending?.drain) await this.#setup(pending.drain);
					if (delivery) {
						if (this.#pending !== pending || !pending || pending.state !== "parked")
							throw new Error("Antigravity CLI tool continuation was interrupted");
						this.#releasePending()?.settle(delivery.mcp);
						// agy awaits every sibling call of one response, so the next one becomes this step's tool call.
						const sibling = this.#queued.shift();
						if (sibling) this.#park(sibling, step);
					}
				}
			} else {
				// The instructions ride on the session; a new or restored conversation continues from the transcript.
				const chunks = replayChunks ?? replayPrompts(plan.replay, replayOptions);
				if (chunks.length === 0) throw new Error("Antigravity CLI has nothing new to send for this request");
				await this.#deliverPrompts(chunks, model.id, step);
			}
			step.delivered = true;
			await step.done.promise;
		} catch (error) {
			if (!step.interrupting) this.#fail(error);
			throw step.aborted ? new Error("Request was aborted") : mapAgyError(error);
		} finally {
			options.signal?.removeEventListener("abort", onAbort);
			if (this.#step === step) this.#step = undefined;
			this.#armIdleStop();
		}
	}

	/** Immediately stop all work and settle promises/timers; retained disk history can still be forked. */
	close(): void {
		this.#cancelIdleStop();
		this.#fail(new Error("Antigravity CLI session closed"));
		this.#conversation = undefined;
		this.#recorded = undefined;
		this.#unreportedUsage = undefined;
	}

	/**
	 * Return this closed host for an in-process warm revive while it still owns on-disk
	 * conversations, so reloading an owned tip checkpoint stays in place instead of forking.
	 */
	retainClosedForRevive(): ProviderSessionState | undefined {
		return this.#ownedConversations.size > 0 && !this.#process && !this.hasPendingTurn ? this : undefined;
	}

	/** Stop first, await process exit, then remove only conversations this host created (never fork sources). */
	async dispose(): Promise<void> {
		this.close();
		await withTimeout(
			Promise.all(this.#exits),
			this.#options.cancelTimeoutMs,
			"Antigravity CLI did not exit",
			this.#options.schedule,
		);
		await Promise.all([...this.#ownedConversations].map(([id, dir]) => deleteConversation(dir, id)));
		this.#ownedConversations.clear();
	}

	/**
	 * Release completed ephemeral conversation state and delete its on-disk store while keeping
	 * the warm ACP subprocess alive for reuse by another one-shot request. Returns false if the
	 * process is no longer healthy or still holds pending state (caller should `dispose()`).
	 */
	async recycle(): Promise<boolean> {
		if (!this.#process || this.hasPendingTurn) return false;
		this.#cancelIdleStop();
		try {
			await withTimeout(
				this.#unloadConversation(),
				this.#options.cancelTimeoutMs,
				"Antigravity CLI did not close conversation",
				this.#options.schedule,
			);
		} catch {
			return false;
		}
		const owned = [...this.#ownedConversations];
		this.#ownedConversations.clear();
		await Promise.allSettled(owned.map(([id, dir]) => deleteConversation(dir, id)));
		this.#conversation = undefined;
		this.#ledger = undefined;
		this.#recorded = undefined;
		this.#unreportedUsage = undefined;
		this.#contextTokens = 0;
		this.#held = undefined;
		this.#resetAnnouncements();
		if (!this.#process || this.hasPendingTurn) return false;
		this.#armIdleStop();
		return true;
	}

	async #resolveToolResultArtifactRef(
		result: ToolResultMessage,
		name: string,
		options: AgyStepOptions,
	): Promise<string | undefined> {
		const inspected = inspectToolResultForBudget(result, name, {
			budgets: this.#options.toolResultBudgets,
		});
		if (!inspected.exceedsBudget) return undefined;
		if (inspected.existingArtifactRef) return inspected.existingArtifactRef;
		if (options.saveArtifact) {
			try {
				const ref = await options.saveArtifact(inspected.fullText);
				if (ref) return ref;
			} catch (error) {
				logger.warn("Antigravity CLI failed to save tool result artifact", {
					tool: name,
					error: error instanceof Error ? error.message : String(error),
				});
			}
		}
		return this.#writeFallbackToolResultSpill(result.toolCallId, inspected.fullText);
	}

	async #writeFallbackToolResultSpill(toolCallId: string, fullText: string): Promise<string | undefined> {
		if (!this.#geminiDir) return undefined;
		const spillDir = path.join(this.#geminiDir, "tool-results");
		const safeId = toolCallId.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64) || "result";
		const filePath = path.join(spillDir, `${safeId}-${crypto.randomUUID().slice(0, 8)}.log`);
		try {
			await Bun.write(filePath, fullText);
			return filePath;
		} catch (error) {
			logger.warn("Antigravity CLI failed to write fallback tool result spill", {
				filePath,
				error: error instanceof Error ? error.message : String(error),
			});
			return undefined;
		}
	}

	async #setup<T>(operation: Promise<T>): Promise<T> {
		const step = this.#step;
		if (!step) throw new Error("Antigravity CLI request ended during setup");
		return withTimeout(
			Promise.race([operation, step.interrupted.promise]),
			this.#options.startupTimeoutMs,
			"Antigravity CLI setup timed out",
			this.#options.schedule,
		);
	}

	/**
	 * Steer acceptance waits out the whole previous model call, so it uses its own
	 * `steerTimeoutMs` instead of the `startupTimeoutMs` cap that #setup enforces.
	 */
	async #awaitSteerAcceptance(previous: Turn): Promise<void> {
		const step = this.#step;
		if (!step) throw new Error("Antigravity CLI request ended during setup");
		await Promise.race([
			withTimeout(
				previous.response.promise,
				this.#options.steerTimeoutMs,
				"Antigravity CLI did not accept steering",
				this.#options.schedule,
			),
			step.interrupted.promise,
		]);
	}

	#requireProcess(): AgyProcess {
		if (!this.#process) throw new Error("Antigravity CLI process is unavailable");
		return this.#process;
	}

	#cancelIdleStop(): void {
		this.#idleStop?.cancel();
		this.#idleStop = undefined;
	}

	/** Park an idle, turn-free ACP process briefly before stopping it; the next turn reloads the disk history. */
	#armIdleStop(): void {
		this.#cancelIdleStop();
		if (!this.#process || this.hasPendingTurn) return;
		this.#idleStop = this.#options.schedule(this.#options.idleStopMs, () => {
			this.#idleStop = undefined;
			if (this.#process && !this.hasPendingTurn) this.#stopProcess();
		});
	}

	async #startProcess(
		bridged: readonly BridgedTool[],
		instructions: string,
		instructionsKey: string,
		toolsKey: string,
		cwd: string,
		step: ActiveStep,
		options: AgyStepOptions,
	): Promise<void> {
		const detached = this.#pending?.state === "detached" ? this.#pending : undefined;
		const ledger = this.#ledger;
		this.#stopProcess();
		if (detached) {
			this.#pending = detached;
			this.#ledger = ledger;
		}
		const token = {};
		const starting = this.#options.startTransport({
			geminiDir: this.#geminiDir,
			cwd,
			sandbox: options.sandbox ?? true,
			tools: bridged.map(tool => tool.definition),
			signal: step.controller.signal,
			onCall: async (name, args, id) => {
				try {
					return await this.#onToolCall(token, name, args, id);
				} catch (error) {
					if (this.#process?.token === token) this.#fail(error);
					return errorOutput("Tool transport failed; the turn was stopped.");
				}
			},
			onUpdate: update => {
				if (this.#process?.token !== token) return;
				try {
					this.#onUpdate(update);
				} catch (error) {
					this.#fail(error);
				}
			},
		});
		void starting.then(
			transport => {
				if (step.controller.signal.aborted) transport.close();
			},
			() => undefined,
		);
		const transport = await this.#setup(starting);
		const agy: AgyProcess = {
			connection: transport.connection,
			exited: transport.exited,
			close: () => transport.close(),
			token,
			toolsKey,
			credentialVersion: options.credentialVersion,
			tools: new Map(bridged.map(tool => [tool.definition.name, tool])),
			instructions,
			instructionsKey,
			workspaceTools: bridged.filter(tool => tool.target !== tool.definition.name).map(tool => tool.definition.name),
			supportsFork: false,
			cwd,
			onClosed: () => {
				if (this.#process === agy) this.#fail(withStderr("Antigravity CLI ACP connection closed", transport));
			},
		};
		this.#process = agy;
		this.#exits.add(transport.exited);
		void transport.exited.then(
			code => {
				this.#exits.delete(transport.exited);
				if (this.#process === agy) this.#fail(withStderr(`Antigravity CLI exited with code ${code}`, transport));
			},
			() => {
				if (this.#process === agy) this.#fail(new Error("Antigravity CLI process exit failed"));
			},
		);
		agy.connection.signal.addEventListener("abort", agy.onClosed, { once: true });
		if (agy.connection.signal.aborted) agy.onClosed();
		let initialized: InitializeResponse;
		try {
			initialized = await this.#setup(
				agy.connection.initialize({
					protocolVersion: 1,
					clientCapabilities: { fs: { readTextFile: false, writeTextFile: false }, terminal: false },
				}),
			);
		} catch (error) {
			if (step.controller.signal.aborted || !(error instanceof Error)) throw error;
			throw withStderr(error.message, transport);
		}
		const sessionCapabilities = initialized?.agentCapabilities?.sessionCapabilities;
		agy.supportsFork =
			typeof agy.connection.unstable_forkSession === "function" &&
			isRecord(sessionCapabilities) &&
			sessionCapabilities.fork !== undefined &&
			sessionCapabilities.fork !== null;
	}

	#stopProcess(): void {
		const agy = this.#process;
		this.#process = undefined;
		if (this.#turn || this.#pending) this.#ledger = undefined;
		this.#turn?.stopped.reject(new Error("Antigravity CLI turn stopped"));
		this.#turn = undefined;
		for (const turn of this.#turns) {
			const error = new Error("Antigravity CLI turn stopped");
			turn.stopped.reject(error);
			turn.response.reject(error);
		}
		this.#turns.clear();
		const cancelled = errorOutput("Tool call cancelled: the host stopped this turn.");
		this.#releasePending()?.settle(cancelled);
		this.#dropQueued(cancelled);
		this.#resetAnnouncements();
		if (this.#conversation) this.#conversation.loaded = false;
		if (agy) {
			agy.connection.signal.removeEventListener("abort", agy.onClosed);
			agy.close();
		}
	}

	async #unloadConversation(): Promise<void> {
		const conversation = this.#conversation;
		if (conversation?.loaded) {
			await this.#requireProcess().connection.closeSession({ sessionId: conversation.id });
			conversation.loaded = false;
		}
	}

	async #forkConversation(sourceId: string, cwd: string): Promise<void> {
		conversationStorePath(this.#geminiDir, sourceId);
		const agy = this.#requireProcess();
		const forkSession = agy.connection.unstable_forkSession;
		if (!forkSession) throw new Error("Antigravity CLI does not support session/fork");
		await this.#unloadConversation();
		const loading = {};
		this.#loading = loading;
		try {
			const step = this.#step;
			const forked = await forkSession.call(agy.connection, {
				sessionId: sourceId,
				cwd,
				mcpServers: [],
				_meta: instructionsMeta(agy.instructions),
			});
			if (this.#process !== agy || step !== this.#step || step?.controller.signal.aborted)
				throw new Error("Antigravity CLI fork was interrupted");
			conversationStorePath(this.#geminiDir, forked.sessionId);
			this.#own(forked.sessionId);
			this.#conversation = {
				id: forked.sessionId,
				loaded: true,
				geminiDir: this.#geminiDir,
				agyModels: modelValues(forked.configOptions),
				defaultEffort: thoughtLevel(forked.configOptions),
			};
			this.#contextTokens = 0;
		} finally {
			if (this.#loading === loading) this.#loading = undefined;
		}
	}

	/**
	 * Without a live ledger, take up the on-disk conversation the newest step ran in, as its
	 * recorded ledger describes it; `planTurn` resumes it only while that ledger still holds.
	 * The store may also hold the input of a prompt that failed after the ledger was recorded;
	 * resuming then delivers that input again.
	 */
	#reattach(messages: readonly Message[]): boolean {
		const id = latestConversationId(messages);
		// Only another live conversation keeps the host. A stopped one yields, such as a fork whose first
		// step failed before any published step named it.
		if (!id || (this.#conversation?.loaded && this.#conversation.id !== id)) return false;
		let ledger: Ledger | undefined;
		try {
			const from = locateConversation(this.#geminiDir, id);
			ledger = from ? readLedger(from, id) : undefined;
		} catch (error) {
			logger.debug("Antigravity CLI conversation is not reattachable", { error: String(error) });
		}
		if (!ledger) return false;
		if (this.#conversation?.id !== id) this.#conversation = { id, loaded: false };
		this.#ledger = ledger;
		this.#recorded = { conversationId: id, entries: ledger.entries.length };
		return true;
	}

	/**
	 * The conversation to load for `id`. Only a conversation this host created in the current account
	 * directory loads in place; any other copy is forked in whole, so a rotated account or another session
	 * sharing the transcript never writes the same store.
	 */
	#claim(id: string): string {
		if (this.#ownedConversations.get(id) === this.#geminiDir) return id;
		const from = locateConversation(this.#geminiDir, id);
		if (!from) throw new Error("Antigravity CLI conversation store is missing");
		return this.#own(forkConversation(from, id, this.#geminiDir));
	}

	#own(id: string): string {
		this.#ownedConversations.set(id, this.#geminiDir);
		return id;
	}

	/** Hold `transcript` as the conversation's content and record what is new in its on-disk ledger. */
	#commitLedger(conversationId: string, transcript: readonly Message[], pendingToolCallId?: string): void {
		const ledger: Ledger = { entries: ledgerEntries(transcript), pendingToolCallId };
		this.#ledger = ledger;
		const recorded = this.#recorded?.conversationId === conversationId ? this.#recorded.entries : 0;
		try {
			appendLedger(this.#geminiDir, conversationId, ledger, recorded);
			this.#recorded = { conversationId, entries: ledger.entries.length };
		} catch (error) {
			this.#recorded = undefined;
			logger.debug("Antigravity CLI ledger was not recorded", { error: String(error) });
		}
	}

	async #loadConversation(id: string, cwd: string): Promise<void> {
		conversationStorePath(this.#geminiDir, id);
		const agy = this.#requireProcess();
		await this.#unloadConversation();
		const loading = {};
		this.#loading = loading;
		try {
			const step = this.#step;
			const loaded = await agy.connection.loadSession({
				sessionId: id,
				cwd,
				mcpServers: [],
				_meta: instructionsMeta(agy.instructions),
			});
			if (this.#process !== agy || step !== this.#step || step?.controller.signal.aborted)
				throw new Error("Antigravity CLI load was interrupted");
			this.#conversation = {
				id,
				loaded: true,
				geminiDir: this.#geminiDir,
				agyModels: modelValues(loaded.configOptions),
				defaultEffort: thoughtLevel(loaded.configOptions),
			};
			this.#contextTokens = 0;
		} finally {
			if (this.#loading === loading) this.#loading = undefined;
		}
	}

	async #configure(model: Model, effort: string | undefined): Promise<void> {
		const conversation = this.#conversation;
		if (!conversation) throw new Error("Antigravity CLI conversation is unavailable");
		const connection = this.#requireProcess().connection;
		const agyModel = agyModelValue(model, effort, conversation.agyModels);
		if (conversation.agyModel !== agyModel) {
			const response = await connection.setSessionConfigOption({
				sessionId: conversation.id,
				configId: "model",
				value: agyModel,
			});
			conversation.agyModel = agyModel;
			conversation.agyModels = modelValues(response.configOptions) ?? conversation.agyModels;
			conversation.defaultEffort = thoughtLevel(response.configOptions) ?? conversation.defaultEffort;
			conversation.effort = thoughtLevel(response.configOptions);
		}
		conversation.model = model.id;
		// An effort-suffixed model value already pins the thought level.
		const desired = agyModel === model.id ? (effort ?? conversation.defaultEffort) : undefined;
		if (desired && conversation.effort !== desired) {
			await connection.setSessionConfigOption({
				sessionId: conversation.id,
				configId: "thought_level",
				value: desired,
			});
			conversation.effort = desired;
		}
		conversation.requestedEffort = effort;
	}

	/**
	 * Send one or more prompt chunks. Leading chunks run quietly as acknowledgement turns so
	 * large transcripts or user pastes never hit agy's per-prompt truncation limit. Keep the
	 * already-configured effort across every chunk: agy maps effort levels to distinct backend
	 * model enums, so switching effort between seed and final chunks invalidates 100% of the
	 * warmed prefix cache.
	 */
	async #deliverPrompts(prompts: readonly ContentBlock[][], modelId: string, step: ActiveStep): Promise<void> {
		if (prompts.length === 0) return;
		if (prompts.length > 1) {
			step.seeding = true;
			try {
				for (let index = 0; index < prompts.length - 1; index++) {
					await this.#runSeedTurn(prompts[index]!, step, modelId);
				}
			} finally {
				step.seeding = false;
			}
			step.controller.signal.throwIfAborted();
		}
		this.#prompt(modelId, prompts[prompts.length - 1]!);
	}

	/** Execute one quiet history-seeding turn without emitting output or recording a ledger step. */
	async #runSeedTurn(blocks: ContentBlock[], step: ActiveStep, modelId: string): Promise<void> {
		step.controller.signal.throwIfAborted();
		const conversation = this.#conversation;
		if (!conversation) throw new Error("Antigravity CLI conversation is unavailable");
		const turn: Turn = {
			conversationId: conversation.id,
			modelId,
			response: Promise.withResolvers<PromptResponse>(),
			stopped: Promise.withResolvers<never>(),
			cancelling: false,
		};
		turn.stopped.promise.catch(() => undefined);
		this.#held = undefined;
		this.#turn = turn;
		this.#turns.add(turn);
		try {
			void this.#requireProcess()
				.connection.prompt({ sessionId: conversation.id, prompt: blocks })
				.then(turn.response.resolve, turn.response.reject);
		} catch (error) {
			turn.response.reject(error);
		}
		let response: PromptResponse;
		try {
			response = await Promise.race([turn.response.promise, turn.stopped.promise, step.interrupted.promise]);
		} finally {
			this.#turns.delete(turn);
			if (this.#turn === turn) this.#turn = undefined;
			this.#resetAnnouncements();
		}
		// A seeding prompt still bills its model calls; the live turn's step publishes them.
		this.#recordUsage(turn, response.usage);
		const held = this.#takeHeld();
		if (held?.kind === "text") {
			const detail = FINAL_NOTICE.exec(held.text)?.[1]?.trim();
			if (detail) {
				const exhausted = quotaNotice(FINAL_NOTICE, held.text);
				throw exhausted ? rateLimitError(exhausted) : noticeError(detail);
			}
		}
		if (response.stopReason !== "end_turn") {
			throw new Error(`Antigravity CLI history loading ended unexpectedly (${response.stopReason})`);
		}
	}

	#prompt(modelId: string, blocks: ContentBlock[]): void {
		const conversation = this.#conversation;
		if (!conversation) throw new Error("Antigravity CLI conversation is unavailable");
		const turn: Turn = {
			conversationId: conversation.id,
			modelId,
			response: Promise.withResolvers<PromptResponse>(),
			stopped: Promise.withResolvers<never>(),
			cancelling: false,
		};
		turn.stopped.promise.catch(() => undefined);
		this.#held = undefined;
		this.#turn = turn;
		this.#turns.add(turn);
		void turn.response.promise
			.then(
				response => {
					this.#turns.delete(turn);
					this.#recordUsage(turn, response.usage);
					this.#turnEnded(turn, response);
				},
				error => {
					this.#turns.delete(turn);
					if (this.#turn === turn && !turn.cancelling) this.#fail(error);
				},
			)
			.catch(error => this.#fail(error));
		try {
			void this.#requireProcess()
				.connection.prompt({ sessionId: conversation.id, prompt: blocks })
				.then(turn.response.resolve, turn.response.reject);
		} catch (error) {
			turn.response.reject(error);
		}
	}

	/** Add a prompt's totals to the unreported ones of the same conversation and model, or replace those. */
	#recordUsage(turn: Turn, usage: AgyUsage | null | undefined): void {
		if (!usage) return;
		const unreported = this.#unreportedUsage;
		const same = unreported?.conversationId === turn.conversationId && unreported.modelId === turn.modelId;
		this.#unreportedUsage = {
			conversationId: turn.conversationId,
			modelId: turn.modelId,
			usage: same ? addUsage(unreported.usage, usage) : usage,
		};
	}

	/** Clear the unreported totals; return them only to a step of their own conversation and model. */
	#takeUnreportedUsage(conversationId: string, modelId: string): AgyUsage | undefined {
		const unreported = this.#unreportedUsage;
		this.#unreportedUsage = undefined;
		return unreported?.conversationId === conversationId && unreported.modelId === modelId
			? unreported.usage
			: undefined;
	}

	#releasePending(): PendingCall | undefined {
		const pending = this.#pending;
		this.#pending = undefined;
		pending?.expiry.cancel();
		return pending;
	}

	#detach(pending: PendingCall): void {
		if (this.#pending !== pending || pending.state !== "parked") return;
		pending.expiry.cancel();
		this.#dropQueued(errorOutput("Tool call cancelled before execution: the turn was interrupted."));
		pending.state = "cancelling";
		pending.drain = this.#cancelTurn().then(() => {
			if (this.#pending !== pending)
				throw new Error("Antigravity CLI tool call was interrupted during cancellation");
			pending.state = "detached";
			pending.settle(
				errorOutput(
					"Tool transport cancelled while the host continues execution; the actual result will follow in a new turn.",
				),
			);
		});
		void pending.drain.catch(error => this.#fail(error));
	}

	/** cancel() writes a notification; only the outstanding prompt's cancelled response acknowledges it. */
	#cancelTurn(): Promise<void> {
		const turn = this.#turn;
		if (!turn) return Promise.resolve();
		if (turn.cancellation) return turn.cancellation;
		turn.cancelling = true;
		turn.cancellation = (async () => {
			const connection = this.#requireProcess().connection;
			const [, response] = await withTimeout(
				Promise.race([
					Promise.all([connection.cancel({ sessionId: turn.conversationId }), turn.response.promise]),
					turn.stopped.promise,
				]),
				this.#options.cancelTimeoutMs,
				"Antigravity CLI did not confirm cancellation",
				this.#options.schedule,
			);
			if (response.stopReason !== "cancelled" || this.#turn !== turn)
				throw new Error("Antigravity CLI cancellation was not acknowledged");
			this.#turn = undefined;
			this.#resetAnnouncements();
		})();
		return turn.cancellation;
	}

	/**
	 * A user interrupt cancels agy's turn but keeps its process and conversation, so the
	 * next request continues it rather than reseeding the whole transcript.
	 */
	#interrupt(step: ActiveStep): void {
		const error = new Error("Request was aborted");
		step.interrupting = true;
		step.controller.abort(error);
		step.interrupted.reject(error);
		step.done.reject(error);
		this.#held = undefined;
		const conversationId = this.#turn?.conversationId;
		this.#interruption = this.#cancelTurn()
			.then(
				() => {
					if (conversationId) this.#commitLedger(conversationId, step.messages);
					else this.#ledger = { entries: ledgerEntries(step.messages) };
				},
				() => {
					this.#ledger = undefined;
					this.#stopProcess();
				},
			)
			.finally(() => {
				this.#interruption = undefined;
			});
	}

	async #abandonTurn(): Promise<void> {
		this.#ledger = undefined;
		this.#pending?.expiry.cancel();
		try {
			if (this.#pending?.drain) await this.#pending.drain;
			await this.#cancelTurn();
			const cancelled = errorOutput("Tool call cancelled: the supplied conversation changed.");
			this.#releasePending()?.settle(cancelled);
			this.#dropQueued(cancelled);
		} catch {
			// A dead or unresponsive process cannot safely continue; the supplied transcript can.
			this.#stopProcess();
		}
	}

	async #onToolCall(token: object, name: string, args: unknown, callerId: string | undefined): Promise<McpToolOutput> {
		const agy = this.#process;
		if (!agy || agy.token !== token) return errorOutput("Tool call belongs to a stopped process.");
		if (this.#interruption) return errorOutput("Tool call cancelled: the user interrupted this turn.");
		if (this.#step?.seeding) {
			return errorOutput("Conversation history is still loading. Do not call tools yet; reply only with OK.");
		}
		const tool = agy.tools.get(name);
		if (!tool) return errorOutput(TOOL_UNAVAILABLE);
		// agy's own subagents run in child conversations whose calls carry their own id and
		// are never announced on ours; refuse them to the subagent instead of failing the turn.
		if (callerId !== undefined && this.#conversation && callerId !== this.#conversation.id) {
			logger.debug("Antigravity CLI tool call from another conversation refused", { tool: name });
			return errorOutput(
				"Tool call rejected; no execution occurred. Workspace tools are only available in the main conversation: return to it and call the tool there.",
			);
		}
		const turn = this.#turn;
		// The announcement orders the call after the text agy streamed before it; ACP and MCP are separate channels.
		const announced = await this.#awaitAnnouncement(name);
		const step = this.#step;
		const live = step && !step.writer.done && !step.aborted ? step : undefined;
		// A sibling from the parked call's response queues behind it. A call while the held call is
		// cancelling or detached cannot run: refuse it to the model instead of killing the whole request.
		if (
			this.#process === agy &&
			this.#pending &&
			this.#pending.state !== "parked" &&
			this.#turn &&
			!this.#turn.cancelling &&
			(callerId === undefined || callerId === this.#conversation?.id)
		) {
			return errorOutput(
				"Tool call rejected; no execution occurred. Another tool call is in progress: call tools one at a time and retry this call after it returns.",
			);
		}
		const rejection = this.#rejectCall(agy, callerId, turn, step);
		if (rejection) {
			logger.warn("Antigravity CLI tool call rejected", {
				reason: rejection,
				tool: name,
				announced,
				callerId: callerId?.slice(0, MAX_DIAGNOSTIC_TOOL_NAME),
				conversationId: this.#conversation?.id,
				pendingState: this.#pending?.state,
				queued: this.#queued.length,
			});
			if (this.#process === agy)
				this.#fail(
					new Error(`Antigravity CLI requested a tool outside the active step (${rejection}, tool ${name})`),
				);
			return errorOutput("Tool call rejected; no execution occurred.");
		}
		// agy sometimes skips the tool_call announcement (seen for parallel calls to
		// list_dir/run_command); the checks above still tie the call to this step.
		if (!announced) {
			logger.warn("Antigravity CLI tool call arrived before its announcement", {
				tool: name,
				timeoutMs: this.#options.announcementTimeoutMs,
			});
		}
		const validation = validateJsonSchemaValue(tool.definition.inputSchema, args);
		if (!validation.success) return errorOutput(describeToolArguments(tool.definition, args, validation));
		if (!isRecord(args)) return errorOutput(describeToolArguments(tool.definition, args));
		const translated = tool.translate(args);
		const result = Promise.withResolvers<McpToolOutput>();
		const pending: PendingCall = {
			call: {
				type: "toolCall",
				id: `agy_${crypto.randomUUID().replaceAll("-", "")}`,
				name: tool.target,
				arguments: translated,
			},
			name,
			...(translated === args ? {} : { agyCall: { name, arguments: args } }),
			state: "parked",
			settle: result.resolve,
			expiry: this.#options.schedule(this.#options.holdLimitMs, () => {
				if (this.#pending === pending) this.#detach(pending);
				else pending.expired = true;
			}),
		};
		if (live && !this.#pending) this.#park(pending, live);
		else this.#queued.push(pending);
		return result.promise;
	}

	/**
	 * Why an MCP call from `agy`, received during `turn`, cannot run now, or undefined when it can park or queue.
	 * A call whose turn ended while it awaited its announcement belongs to no live prompt.
	 */
	#rejectCall(
		agy: AgyProcess,
		callerId: string | undefined,
		turn: Turn | undefined,
		step: ActiveStep | undefined,
	): string | undefined {
		if (this.#process !== agy) return "process replaced";
		const conversationId = this.#conversation?.id;
		if (!conversationId) return "no conversation";
		if (callerId !== undefined && callerId !== conversationId) return "foreign conversation";
		if (!this.#turn) return "no turn";
		if (this.#turn.cancelling) return "turn cancelling";
		// A sibling from the parked call's response waits its turn; any other call needs a live step.
		if (this.#pending) return this.#pending.state === "parked" ? undefined : `pending call ${this.#pending.state}`;
		if (this.#turn !== turn) return "turn replaced";
		if (!step) return "no step";
		if (step.aborted) return "step aborted";
		if (step.writer.done) return "step finished";
		return undefined;
	}

	/** Publish `pending` as the step's tool call and hold its MCP request until omp returns the result. */
	#park(pending: PendingCall, step: ActiveStep): void {
		const conversationId = this.#conversation?.id;
		if (!conversationId) throw new Error("Antigravity CLI conversation is unavailable");
		this.#pending = pending;
		this.#releaseHeld(step.writer);
		step.writer.toolCall(pending.call);
		step.writer.usage(this.#contextTokens, this.#takeUnreportedUsage(conversationId, step.writer.output.model));
		const transcript = [...step.messages, step.writer.output];
		const digest = transcriptDigest(transcript);
		step.writer.finish("toolUse", {
			type: "antigravityCli",
			conversationId,
			digest,
			...(pending.agyCall ? { call: pending.agyCall } : {}),
		});
		this.#commitLedger(conversationId, transcript, pending.call.id);
		step.done.resolve();
		// Its hold limit passed while queued; omp still runs it and agy receives the result in a new turn.
		if (pending.expired) this.#detach(pending);
	}

	/** Answer every queued sibling call; none of them ran. */
	#dropQueued(output: McpToolOutput): void {
		for (const call of this.#queued.splice(0)) {
			call.expiry.cancel();
			call.settle(output);
		}
	}

	/** A finished prompt owes no announcements; dropping them keeps one turn's misses from delaying the next. */
	#resetAnnouncements(): void {
		for (const waiter of this.#announcementWaiters) waiter.finish(false);
		this.#announced.clear();
		this.#unannounced.clear();
	}

	/** Resolves false when agy's announcement misses the timeout or the turn stops first. */
	#awaitAnnouncement(name: string): Promise<boolean> {
		const count = this.#announced.get(name) ?? 0;
		if (count > 0) {
			this.#announced.set(name, count - 1);
			return Promise.resolve(true);
		}
		const result = Promise.withResolvers<boolean>();
		const waiter = {
			name,
			finish: (announced: boolean) => {
				timer.cancel();
				this.#announcementWaiters.delete(waiter);
				result.resolve(announced);
			},
		};
		const timer = this.#options.schedule(this.#options.announcementTimeoutMs, () => {
			this.#unannounced.set(name, (this.#unannounced.get(name) ?? 0) + 1);
			waiter.finish(false);
		});
		this.#announcementWaiters.add(waiter);
		return result.promise;
	}

	#onUpdate(notification: SessionNotification): void {
		if (this.#loading || !this.#turn || notification.sessionId !== this.#conversation?.id || this.#turn.cancelling)
			return;
		const update = notification.update;
		const writer = this.#step?.aborted || this.#step?.seeding ? undefined : this.#step?.writer;
		switch (update.sessionUpdate) {
			case "agent_message_chunk":
			case "agent_thought_chunk": {
				if (update.content.type !== "text") return;
				this.#stream(
					update.sessionUpdate === "agent_message_chunk" ? "text" : "thinking",
					update.content.text,
					writer,
				);
				return;
			}
			case "usage_update":
				this.#contextTokens = update.used;
				return;
			case "tool_call": {
				if (this.#step?.seeding) return;
				const name = MCP_TOOL_NAME.exec(update.title)?.[1];
				if (!name) {
					if (this.#process?.tools.size === 0 || (update.kind && WORKSPACE_KINDS[update.kind])) {
						this.#redirectNative();
					}
					return;
				}
				const late = this.#unannounced.get(name) ?? 0;
				if (late > 0) {
					this.#unannounced.set(name, late - 1);
					return;
				}
				const waiter = [...this.#announcementWaiters].find(candidate => candidate.name === name);
				if (waiter) waiter.finish(true);
				else this.#announced.set(name, (this.#announced.get(name) ?? 0) + 1);
				return;
			}
		}
	}

	/**
	 * agy's own workspace tools run in a box without the project, so a call to one is steered
	 * once per step toward the workspace tools. For explicitly toolless requests (e.g. titles,
	 * judges, summaries), any native tool call is steered back to answering from the prompt alone.
	 * Never while a workspace tool call is parked: that turn resumes with its result.
	 */
	#redirectNative(): void {
		const step = this.#step;
		const agy = this.#process;
		if (!step || !agy || step.redirected || step.aborted || this.#pending || !this.#turn || this.#turn.cancelling)
			return;
		let steer: string;
		if (agy.workspaceTools.length > 0) {
			steer = prompt.render(nativeToolTemplate, { tools: agy.workspaceTools });
		} else if (agy.tools.size === 0) {
			steer = prompt.render(noToolsTemplate, {});
		} else {
			return;
		}
		step.redirected = true;
		this.#releaseHeld(step.writer);
		this.#prompt(step.writer.output.model, [{ type: "text", text: steer }]);
	}

	/**
	 * ACP may split a retry notice across chunks, so the unfinished last line is withheld
	 * until it either reads as a quota notice or can no longer become one. A trailing
	 * warning line is withheld until the turn continues past it or ends on it.
	 */
	#stream(kind: "text" | "thinking", chunk: string, writer: StepWriter | undefined): void {
		if (this.#held?.kind !== kind) this.#releaseHeld(writer);
		const text = (this.#held?.text ?? "") + chunk;
		this.#held = undefined;
		const exhausted = quotaNotice(RETRY_NOTICE, text);
		if (exhausted) {
			this.#rateLimited(exhausted);
			return;
		}
		const lineStart = text.lastIndexOf("\n") + 1;
		const retryStart = mayBecomeRetryNotice(text.slice(lineStart)) ? lineStart : text.length;
		let visible = text.slice(0, Math.min(retryStart, TRAILING_WARNING.exec(text)?.index ?? text.length));
		// Whitespace before any output waits with what follows it, so a turn that only reports
		// agy's failure emits nothing and omp can still retry the request.
		if (!visible.trim() && !(writer && hasUsableOutput(writer))) visible = "";
		if (visible.length < text.length) this.#held = { kind, text: text.slice(visible.length) };
		if (visible) emit(writer, kind, visible);
	}

	#takeHeld(): { kind: "text" | "thinking"; text: string } | undefined {
		const held = this.#held;
		this.#held = undefined;
		return held;
	}

	#releaseHeld(writer: StepWriter | undefined): void {
		const held = this.#takeHeld();
		if (held) emit(writer, held.kind, held.text);
	}

	/**
	 * agy <1.5.14 retries quota failures itself and only reports each attempt as message text.
	 * Stop its retry loop and surface a 429 so omp can rotate credentials or fall back.
	 */
	#rateLimited(detail: string): void {
		const error = rateLimitError(detail);
		const fail = () => this.#fail(error);
		this.#cancelTurn().then(fail, fail);
	}

	#turnEnded(turn: Turn, response: PromptResponse): void {
		if (this.#turn !== turn || turn.cancelling) return;
		this.#turn = undefined;
		this.#resetAnnouncements();
		const step = this.#step;
		if (!step || step.writer.done || this.#pending) {
			this.#fail(new Error("Antigravity CLI ended a turn while its tool was still parked"));
			return;
		}
		if (response.stopReason === "cancelled") {
			this.#fail(new Error("Antigravity CLI cancelled the request"));
			return;
		}
		const writer = step.writer;
		const exhausted = this.#held && quotaNotice(FINAL_NOTICE, this.#held.text);
		if (exhausted) {
			this.#fail(rateLimitError(exhausted));
			return;
		}
		// agy ≥1.5.14 ends a failed request on one "⚠ <error>" line: a failure, not a reply.
		const failure =
			this.#held && !hasUsableOutput(writer) ? FINAL_NOTICE.exec(this.#held.text)?.[1]?.trim() : undefined;
		if (failure) {
			this.#fail(noticeError(failure));
			return;
		}
		this.#releaseHeld(writer);
		if (!hasUsableOutput(writer)) {
			this.#fail(new Error("Antigravity CLI ended the request without a usable response"));
			return;
		}
		writer.usage(this.#contextTokens, this.#takeUnreportedUsage(turn.conversationId, turn.modelId));
		const transcript = [...step.messages, writer.output];
		const digest = transcriptDigest(transcript);
		let checkpoint: AntigravityCliCheckpoint | undefined;
		if (response.stopReason === "end_turn") {
			try {
				checkpoint = readConversationCheckpoint(this.#geminiDir, turn.conversationId, digest, step.sessionId);
			} catch {
				logger.debug("Antigravity CLI has no durable turn checkpoint; live continuation remains available");
			}
		}
		writer.finish(response.stopReason === "max_tokens" ? "length" : "stop", {
			type: "antigravityCli",
			conversationId: turn.conversationId,
			digest,
			checkpoint,
		});
		this.#commitLedger(turn.conversationId, transcript);
		step.done.resolve();
	}

	#fail(error: unknown): void {
		if (this.#process || this.#ledger)
			logger.debug("Antigravity CLI host stopped", {
				error: error instanceof Error ? error.message : String(error),
				duringStep: this.#step !== undefined,
			});
		this.#ledger = undefined;
		const step = this.#step;
		if (step) {
			step.controller.abort(error);
			step.interrupted.reject(error);
			step.done.reject(error);
		}
		this.#stopProcess();
	}
}

interface UnreportedUsage {
	conversationId: string;
	modelId: string;
	usage: AgyUsage;
}

/** The sum of two of agy's per-prompt token totals; thought tokens stay absent until a prompt reports them. */
function addUsage(total: AgyUsage, usage: AgyUsage): AgyUsage {
	return {
		inputTokens: total.inputTokens + usage.inputTokens,
		outputTokens: total.outputTokens + usage.outputTokens,
		cachedReadTokens: (total.cachedReadTokens ?? 0) + (usage.cachedReadTokens ?? 0),
		cachedWriteTokens: (total.cachedWriteTokens ?? 0) + (usage.cachedWriteTokens ?? 0),
		thoughtTokens:
			total.thoughtTokens == null && usage.thoughtTokens == null
				? undefined
				: (total.thoughtTokens ?? 0) + (usage.thoughtTokens ?? 0),
		totalTokens: total.totalTokens + usage.totalTokens,
	};
}

/** Production ACP subprocess. Every resource is closed if spawning or setup throws. */
async function startTransport(options: AgyTransportOptions): Promise<AgyTransport> {
	const binary = await fs.realpath(await resolveAgyBinary());
	options.signal.throwIfAborted();
	const nc = $which("nc");
	if (!nc) throw new Error("Antigravity CLI needs nc (netcat) on PATH for its tool bridge");
	const box = options.sandbox ? await sandbox(options.cwd, options.geminiDir, [binary, await fs.realpath(nc)]) : [];
	await removeLegacyAgents(options.geminiDir);
	options.signal.throwIfAborted();
	let agy: AgyAcpProcess | undefined;
	const bridge = new McpBridge(options.tools, options.onCall, () => agy?.close());
	try {
		// agy runs its default agent; omp's instructions ride on each session's `_meta`.
		agy = spawnAgyAcp({
			binary,
			prefix: box,
			geminiDir: options.geminiDir,
			cwd: options.cwd,
			args: ["--ide-mcp-port", String(bridge.port)],
			onUpdate: options.onUpdate,
		});
	} catch (error) {
		bridge.close();
		throw error;
	}
	const child = agy;
	return {
		connection: child.connection,
		exited: child.exited,
		stderr: () => child.stderr(),
		close: () => {
			bridge.close();
			child.close();
		},
	};
}

/** `message` plus agy's stderr tail, so a crash or refused start says why. */
function withStderr(message: string, transport: AgyTransport): Error {
	const stderr = transport.stderr?.();
	return new Error(stderr ? `${message}: ${stderr}` : message);
}

/** ACP `_meta` that appends `instructions` to agy's own system prompt. */
function instructionsMeta(instructions: string): Record<string, unknown> {
	return { antigravity: { systemPrompt: { append: instructions } } };
}

/** Custom agent files earlier releases wrote; agy now runs its default agent. */
async function removeLegacyAgents(geminiDir: string): Promise<void> {
	const directory = path.join(geminiDir, "config", "agents");
	let entries: string[];
	try {
		entries = await fs.readdir(directory);
	} catch (error) {
		if (isEnoent(error)) return;
		throw error;
	}
	const legacy = entries.filter(
		entry => entry === "t3code.md" || entry === "bridge.md" || /^coder-[0-9a-z]+\.md$/.test(entry),
	);
	await Promise.all(legacy.map(entry => fs.rm(path.join(directory, entry), { force: true })));
}

/**
 * bwrap prefix that runs agy with the host filesystem read-only and the home directory and
 * workspace replaced by empty directories, so agy's own file and command tools never reach
 * the project. agy keeps its private `geminiDir`, the `files` it needs, and the network.
 * Other platforms run agy directly.
 *
 * An unprivileged bwrap refuses to start while it holds capabilities, as it does when omp itself
 * runs inside a user namespace (another sandbox or container); `setpriv` clears them first.
 *
 * Missing bwrap/setpriv, or a bwrap that cannot create its namespaces here (user namespaces
 * disabled), returns no prefix with a warning instead of letting agy die at startup.
 */
async function sandbox(cwd: string, geminiDir: string, files: readonly string[]): Promise<string[]> {
	if (process.platform !== "linux") return [];
	const workspace = path.resolve(cwd);
	if (workspace === path.parse(workspace).root)
		throw new Error("Antigravity CLI cannot use the filesystem root as its workspace");
	const launcher = await sandboxLauncher();
	if (!launcher) return [];
	const home = os.homedir();
	const masks = [home, "/tmp", ...(isWithin(workspace, home) || isWithin(workspace, "/tmp") ? [] : [workspace])];
	return [
		...launcher,
		"--ro-bind",
		"/",
		"/",
		"--dev",
		"/dev",
		"--proc",
		"/proc",
		...masks.flatMap(dir => ["--tmpfs", dir]),
		"--dir",
		workspace,
		...files.flatMap(file => ["--ro-bind", file, file]),
		"--bind",
		geminiDir,
		geminiDir,
		"--unshare-pid",
		"--die-with-parent",
		"--chdir",
		workspace,
		"--",
	];
}

let launcherProbe: Promise<string[] | undefined> | undefined;

/** `[setpriv…, bwrap]` when bwrap works in this process, else undefined; probed once per process. */
function sandboxLauncher(): Promise<string[] | undefined> {
	launcherProbe ??= probeSandboxLauncher();
	return launcherProbe;
}

async function probeSandboxLauncher(): Promise<string[] | undefined> {
	const bwrap = $which("bwrap");
	if (!bwrap) {
		logger.warn("Antigravity CLI sandbox disabled: bwrap (bubblewrap) is not on PATH; agy runs unsandboxed");
		return undefined;
	}
	const status = await Bun.file("/proc/self/status").text();
	const capable = /^Cap(?:Inh|Amb|Eff):\s*0*[1-9a-f]/im.test(status);
	const setpriv = capable ? $which("setpriv") : undefined;
	if (capable && !setpriv) {
		logger.warn(
			"Antigravity CLI sandbox disabled: setpriv is needed to start bwrap with capabilities; agy runs unsandboxed",
		);
		return undefined;
	}
	const launcher = [...(setpriv ? [setpriv, "--inh-caps=-all", "--ambient-caps=-all"] : []), bwrap];
	const probe = Bun.spawn([...launcher, "--ro-bind", "/", "/", "--unshare-pid", "--", "true"], {
		stdout: "ignore",
		stderr: "pipe",
	});
	const [code, stderr] = await Promise.all([probe.exited, new Response(probe.stderr).text()]);
	if (code !== 0) {
		logger.warn("Antigravity CLI sandbox disabled: bwrap cannot start here; agy runs unsandboxed", {
			exitCode: code,
			stderr: stderr.trim(),
		});
		return undefined;
	}
	return launcher;
}

function isWithin(child: string, parent: string): boolean {
	const relative = path.relative(parent, child);
	return relative !== ".." && !relative.startsWith(`..${path.sep}`) && !path.isAbsolute(relative);
}

function thoughtLevel(options: SessionConfigOption[] | null | undefined): string | undefined {
	const option = options?.find(candidate => candidate.id === "thought_level");
	return option?.type === "select" ? option.currentValue : undefined;
}

function modelValues(options: SessionConfigOption[] | null | undefined): string[] | undefined {
	const option = options?.find(candidate => candidate.id === "model");
	return option?.type === "select" ? option.options.map(choice => choice.value) : undefined;
}

/**
 * agy's `model` value for an omp model. Depending on sign-in, agy advertises
 * either bare ids with a separate `thought_level` or only effort-suffixed ids
 * such as `gemini-4-hydrogen-high` (#19638). The bare id is kept when agy offers
 * it; otherwise the requested effort's suffix, then the model's default level's,
 * and the bare id only when agy advertises neither.
 */
function agyModelValue(model: Model, effort: string | undefined, advertised: string[] | undefined): string {
	if (!advertised || advertised.includes(model.id)) return model.id;
	for (const level of [effort, model.thinking?.defaultLevel]) {
		if (level && advertised.includes(`${model.id}-${level}`)) return `${model.id}-${level}`;
	}
	return model.id;
}

function errorOutput(text: string): McpToolOutput {
	return { content: [{ type: "text", text }], isError: true };
}

/** The tool name agy called for `result`; its step records agy's form when omp ran the call under another tool. */
function agyToolName(messages: readonly Message[], result: ToolResultMessage): string {
	for (let index = messages.length - 1; index >= 0; index--) {
		const message = messages[index]!;
		if (message.role !== "assistant" || message.providerPayload?.type !== "antigravityCli") continue;
		if (!message.content.some(part => part.type === "toolCall" && part.id === result.toolCallId)) continue;
		return message.providerPayload.call?.name ?? result.toolName;
	}
	return result.toolName;
}

/** Whether a step has produced visible text or a tool call. */
function hasUsableOutput(writer: StepWriter): boolean {
	return writer.output.content.some(
		block => (block.type === "text" && block.text.trim().length > 0) || block.type === "toolCall",
	);
}

/**
 * The error for agy's lone failure line. An expired token is a 401 so omp mints a new one and
 * retries: agy cannot renew a staged token that has no refresh token (an auth-broker grant).
 */
function noticeError(detail: string): Error {
	if (AUTH_EXPIRED.test(detail)) {
		return new ProviderHttpError(`Antigravity CLI authentication failed: ${detail}`, 401);
	}
	if (CONTEXT_OVERFLOW.test(detail)) {
		return new Error(`prompt is too long: Antigravity CLI ${detail}`);
	}
	return new Error(`Antigravity CLI request failed: ${detail}`);
}

/** True while an unterminated line is a prefix of, or an unfinished, agy retry notice. */
function mayBecomeRetryNotice(line: string): boolean {
	const rest = line.replace(NOTICE_MARK, "");
	if (rest.length < NOTICE_HEAD.length) return NOTICE_HEAD.startsWith(rest);
	return rest.startsWith(NOTICE_HEAD) && NOTICE_ATTEMPT.test(rest.slice(NOTICE_HEAD.length));
}

function emit(writer: StepWriter | undefined, kind: "text" | "thinking", text: string): void {
	if (kind === "text") writer?.text(text);
	else writer?.thinking(text);
}

const MAX_DIAGNOSTIC_ISSUES = 8;
const MAX_DIAGNOSTIC_PATH_SEGMENTS = 8;
const MAX_DIAGNOSTIC_PATH_SEGMENT = 64;
const MAX_DIAGNOSTIC_TOOL_NAME = 128;
const MAX_DIAGNOSTIC_SCHEMA = 8_192;
const MAX_DIAGNOSTIC_MESSAGE = 16_384;

/** Explains rejected arguments with the failing paths and the tool's expected schema. */
export function describeToolArguments(
	tool: McpToolDefinition,
	args: unknown,
	validation?: JsonSchemaValidationResult,
): string {
	const name = tool.name.slice(0, MAX_DIAGNOSTIC_TOOL_NAME);
	const schema = JSON.stringify(tool.inputSchema);
	const boundedSchema =
		schema.length > MAX_DIAGNOSTIC_SCHEMA ? `${schema.slice(0, MAX_DIAGNOSTIC_SCHEMA)}...` : schema;
	let problem: string;
	if (!isRecord(args)) problem = "expected an object";
	else {
		const result = validation ?? validateJsonSchemaValue(tool.inputSchema, args);
		if (result.success) problem = "arguments are valid";
		else {
			const shown = result.issues.slice(0, MAX_DIAGNOSTIC_ISSUES);
			const issues = shown
				.map(issue => {
					const path = issue.path
						.slice(0, MAX_DIAGNOSTIC_PATH_SEGMENTS)
						.map(segment => {
							const text = String(segment);
							return text.length > MAX_DIAGNOSTIC_PATH_SEGMENT
								? `${text.slice(0, MAX_DIAGNOSTIC_PATH_SEGMENT)}...`
								: text;
						})
						.join(".");
					return `${path.length === 0 ? "(root)" : path}: ${issue.message}`;
				})
				.join("; ");
			const remaining = result.issues.length - shown.length;
			problem = remaining > 0 ? `${issues}; and ${remaining} more` : issues;
		}
	}
	const message = `Invalid arguments for tool ${name}: ${problem}. Expected schema: ${boundedSchema}`;
	return message.length > MAX_DIAGNOSTIC_MESSAGE ? `${message.slice(0, MAX_DIAGNOSTIC_MESSAGE)}...` : message;
}

function mapAgyError(error: unknown): Error {
	if (error instanceof RequestError && /not logged in|unauthenticated|authentication required/i.test(error.message)) {
		return new Error("Antigravity CLI is not signed in. Run /login and choose Antigravity CLI.");
	}
	if (error instanceof RequestError && CONTEXT_OVERFLOW.test(error.message)) {
		return new Error(`prompt is too long: Antigravity CLI ${error.message}`);
	}
	return error instanceof Error ? error : new Error(String(error));
}

/** Stable key for the MCP tool definitions bound into an `agy acp` process. */
export function agyToolsKey(tools: Context["tools"]): string {
	return stableStringifyJson(bridgeTools(tools ?? []).map(tool => tool.definition));
}

function scheduleTimer(delayMs: number, callback: () => void): AgyTimer {
	const timer = setTimeout(callback, delayMs);
	return { cancel: () => clearTimeout(timer) };
}

async function withTimeout<T>(operation: Promise<T>, ms: number, message: string, schedule: AgyScheduler): Promise<T> {
	const timeout = Promise.withResolvers<never>();
	const timer = schedule(ms, () => timeout.reject(new Error(message)));
	try {
		return await Promise.race([operation, timeout.promise]);
	} finally {
		timer.cancel();
	}
}
