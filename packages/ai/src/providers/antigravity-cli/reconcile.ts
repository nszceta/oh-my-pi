/** Maps omp's per-step transcript onto one stateful agy turn. */
import { isRecord, prompt, stableStringifyJson } from "@oh-my-pi/pi-utils";
import type { ContentBlock } from "@oh-my-pi/pi-utils/acp";
import { matchesShakenText, shakeBlockRanges } from "@oh-my-pi/pi-utils/shake-text";
import { parseSpillUrl, spillUrl } from "@oh-my-pi/pi-utils/spill-url";
import { PROVIDER_IMAGE_OMISSION_TEXT, parseProviderImageOmission } from "../../images/shared";
import type {
	AntigravityCliCheckpoint,
	AntigravityCliToolCall,
	DeveloperMessage,
	ImageContent,
	Message,
	ToolResultMessage,
	UserContentBlock,
	UserMessage,
} from "../../types";
import { flattenFallbackMediaBlocks } from "../vision-guard";
import inputChunkTemplate from "./input-chunk.md" with { type: "text" };
import inputFinalTemplate from "./input-final.md" with { type: "text" };
import lateToolResultTemplate from "./late-tool-result.md" with { type: "text" };
import type { McpContent, McpToolOutput } from "./mcp-bridge";
import resumeTurnTemplate from "./resume-turn.md" with { type: "text" };
import toolResultBlockTemplate from "./tool-result-block.md" with { type: "text" };
import toolResultReferenceTemplate from "./tool-result-reference.md" with { type: "text" };
import transcriptTemplate from "./transcript.md" with { type: "text" };
import transcriptChunkTemplate from "./transcript-chunk.md" with { type: "text" };
import transcriptFinalTemplate from "./transcript-final.md" with { type: "text" };

type LedgerPart = { type: "text"; text: string } | { type: "thinking" | "image" | "toolCall"; value: string };

/** What the live conversation received for one transcript message. */
export interface LedgerEntry {
	digest: string;
	exactDigest: string;
	role: Message["role"];
	/** True when `agy` itself produced this assistant step (`api === "antigravity-acp"`). */
	nativeAssistant?: boolean;
	parts?: LedgerPart[];
	/** Agy's native turn identity also survives local elision of the message's content. */
	turnDigest?: string;
	/** Tool results may be pruned locally while agy keeps the original. */
	toolResult?: { id: string; name: string; isError: boolean };
}
/** The leading transcript represented by the live conversation, one entry per message. */
export interface Ledger {
	entries: LedgerEntry[];
	pendingToolCallId?: string;
}

/** New user-side input for agy. */
export type InputMessage = UserMessage | DeveloperMessage;

export type TurnPlan =
	| { kind: "resume"; toolResult?: ToolResultMessage; input: InputMessage[] }
	| {
			kind: "restore";
			conversationId: string;
			digest: string;
			checkpoint: AntigravityCliCheckpoint;
			replay: Message[];
	  }
	| { kind: "fresh"; replay: Message[] };

/** Reuse only a visible prefix the live conversation holds; otherwise fork a recorded turn end or reseed. */
export function planTurn(messages: readonly Message[], ledger: Ledger | undefined): TurnPlan {
	if (
		ledger &&
		messages.length > ledger.entries.length &&
		ledger.entries.every((entry, index) => holds(entry, messages[index]!))
	) {
		// A user-interrupted step stays in agy's own trajectory; omp keeps only its partial text.
		const tail = messages
			.slice(ledger.entries.length)
			.filter(message => !(message.role === "assistant" && message.stopReason === "aborted"));
		const first = tail[0];
		const toolResult =
			ledger.pendingToolCallId !== undefined &&
			first?.role === "toolResult" &&
			first.toolCallId === ledger.pendingToolCallId
				? first
				: undefined;
		const input = toolResult ? tail.slice(1) : tail;
		if ((ledger.pendingToolCallId === undefined || toolResult) && input.every(isInputMessage)) {
			return { kind: "resume", toolResult, input };
		}
	}
	for (let index = messages.length - 1; index >= 0; index--) {
		const message = messages[index];
		if (message?.role !== "assistant") continue;
		const payload = message.providerPayload;
		if (payload?.type !== "antigravityCli" || !payload.checkpoint) continue;
		if (transcriptDigest(messages.slice(0, index + 1)) !== payload.digest) continue;
		return {
			kind: "restore",
			conversationId: payload.conversationId,
			digest: payload.digest,
			checkpoint: payload.checkpoint,
			replay: messages.slice(index + 1),
		};
	}
	return { kind: "fresh", replay: [...messages] };
}

/** The agy conversation the newest Antigravity CLI step ran in. */
export function latestConversationId(messages: readonly Message[]): string | undefined {
	for (let index = messages.length - 1; index >= 0; index--) {
		const message = messages[index]!;
		if (message.role === "assistant" && message.providerPayload?.type === "antigravityCli") {
			return message.providerPayload.conversationId;
		}
	}
	return undefined;
}

/**
 * Fingerprint the transcript's shape: user and developer content, tool call ids and names,
 * and which call each tool result answers. agy keeps its own copy of tool results, tool
 * arguments and its own steps, while omp rewrites those in place per request (secret
 * redaction, imaging, pruning), so their bytes would break continuation of a live turn.
 * Assistant messages from other providers keep their full content.
 */
export function transcriptDigest(messages: readonly Message[]): string {
	const hash = new Bun.SHA256();
	for (const message of messages) {
		hash.update(stableStringifyJson(messageContent(message)));
		hash.update("\n");
	}
	return hash.digest("hex");
}

/** Record `messages` as the transcript the live conversation now holds. */
export function ledgerEntries(messages: readonly Message[]): LedgerEntry[] {
	return messages.map(message => {
		const parts = ledgerParts(message);
		return {
			digest: transcriptDigest([message]),
			exactDigest: exactMessageDigest(message, parts),
			role: message.role,
			nativeAssistant: message.role === "assistant" && message.api === "antigravity-acp" ? true : undefined,
			parts,
			turnDigest:
				message.role === "assistant" && message.providerPayload?.type === "antigravityCli"
					? message.providerPayload.digest
					: undefined,
			toolResult:
				message.role === "toolResult"
					? { id: message.toolCallId, name: message.toolName, isError: message.isError }
					: undefined,
		};
	});
}

/** Local elisions keep the live conversation intact only when agy still holds the retained content. */
function holds(entry: LedgerEntry, message: Message): boolean {
	if (entry.role !== message.role) return false;
	if (message.role === "toolResult") {
		const result = entry.toolResult;
		if (!result || message.toolCallId !== result.id) return false;
		if (message.prunedAt !== undefined) return true;
		if (message.toolName !== result.name || message.isError !== result.isError) return false;
	}
	// agy owns its own native assistant steps (thinking, text, and original tool-call arguments).
	// Local in-place rewrites on those messages (e.g. tool_call hook argument rewrites in
	// agent-loop, secret redaction, or shaking) preserve the live turn as long as the tool-call
	// `{ id, name }` sequence is unchanged.
	if (
		entry.nativeAssistant &&
		message.role === "assistant" &&
		message.api === "antigravity-acp" &&
		entry.digest === transcriptDigest([message])
	) {
		return true;
	}
	const parts = ledgerParts(message);
	if (entry.exactDigest === exactMessageDigest(message, parts)) return true;
	if (!entry.parts) return false;
	const allowTextElision = message.role !== "toolResult";
	if (matchesParts(parts, entry.parts, { allowTextElision }) === 0) return true;
	if (!entry.parts.some(part => part.type === "image")) return false;

	const prior = imageOmissions(entry.parts);
	const current = imageOmissions(parts);
	const dropped = matchesParts(current.parts, prior.parts, { allowTextElision, allowImageOmission: true });
	if (dropped === undefined || dropped === 0) return false;
	if (current.omitted === "all") return !current.parts.some(part => part.type === "image");
	return typeof prior.omitted === "number" && current.omitted === prior.omitted + dropped;
}

/**
 * agy truncates one prompt's text near this many UTF-8 bytes, keeping the start: agy 1.5.25 has
 * truncated replay at 152,227 characters.
 */
export const AGY_PROMPT_BYTES = 152_000;
// agy wraps the prompt in `<USER_REQUEST>` and appends request metadata inside the same limit.
const PROMPT_RESERVE_BYTES = 4_096;
/** Maximum safe payload bytes for one ACP `session/prompt` call. */
export const SINGLE_PROMPT_BUDGET = AGY_PROMPT_BYTES - PROMPT_RESERVE_BYTES;
// Headroom for chunk headers/footers rendered from the static prompt templates.
const CHUNK_FRAMING_RESERVE = 512;
const MIN_SPLIT_SLICE_BYTES = 4_096;
// Images travel as separate media parts outside `<USER_REQUEST>` text; charge a small marker cost.
const IMAGE_BLOCK_BYTES = 256;
// Reserve 30% of the model context window for agy's system prompt, tools, output, and headroom.
const REPLAY_CONTEXT_FRACTION = 0.7;
const CONSERVATIVE_BYTES_PER_TOKEN = 3;
/** Maximum UTF-8 bytes for one already-succeeded tool call's serialized arguments during replay. */
export const REPLAY_TOOL_CALL_ARGS_MAX_BYTES = 4 * 1024;
/** Maximum UTF-8 bytes kept per string field when eliding an oversized succeeded tool call during replay. */
export const REPLAY_TOOL_CALL_FIELD_MAX_BYTES = 512;
const REPLAY_TOOL_CALL_SUCCEEDED_NOTE = "tool call already succeeded";

export interface ReplayBudgetOptions {
	/** Hard upper bound across all chunks; exceeding it throws a context-overflow error instead of truncating. */
	maxBytes?: number;
	/** Per-prompt UTF-8 byte ceiling (defaults to {@link SINGLE_PROMPT_BUDGET}). */
	chunkBytes?: number;
}

/**
 * Maximum total UTF-8 bytes to replay verbatim into a model with `contextWindow` tokens.
 * Above this ceiling, replay fails with a context-overflow error so omp compacts instead
 * of silently dropping history.
 */
export function maxReplayBytes(contextWindow: number | null | undefined): number | undefined {
	if (!contextWindow || contextWindow <= 0) return undefined;
	return Math.max(
		SINGLE_PROMPT_BUDGET,
		Math.floor(contextWindow * REPLAY_CONTEXT_FRACTION * CONSERVATIVE_BYTES_PER_TOKEN),
	);
}

/**
 * Split standalone prompt blocks (e.g. an oversized live user message or late tool result)
 * into sequential ACP prompts that each stay under {@link AGY_PROMPT_BYTES}, losing zero bytes.
 */
export function chunkInputBlocks(blocks: readonly ContentBlock[], options?: ReplayBudgetOptions): ContentBlock[][] {
	if (blocks.length === 0) return [];
	const limit = options?.chunkBytes ?? SINGLE_PROMPT_BUDGET;
	const totalBytes = blockBytes(blocks);
	if (options?.maxBytes !== undefined && totalBytes > options.maxBytes) {
		throw contextOverflowError("input", totalBytes, options.maxBytes);
	}
	if (totalBytes <= limit) return [[...blocks]];
	const bodyLimit = Math.max(256, limit - CHUNK_FRAMING_RESERVE);
	const parts = packBlocks(blocks, bodyLimit);
	if (parts.length <= 1) return parts;
	const total = parts.length;
	return parts.map((partBlocks, index) => {
		const header =
			index < total - 1
				? prompt.render(inputChunkTemplate, { part: index + 1, total })
				: prompt.render(inputFinalTemplate, { part: total, total });
		return [{ type: "text", text: header }, ...partBlocks];
	});
}

/**
 * Replay earlier turns as labelled text and image blocks, then send trailing input directly.
 * A replay without trailing input was rebuilt mid-turn (e.g. by compaction), so it asks agy
 * to resume that turn. Everything is preserved verbatim without silent clipping or middle-dropping:
 * - When the full transcript fits in one ACP prompt ({@link SINGLE_PROMPT_BUDGET}), returns
 *   a single prompt with zero overhead.
 * - When it exceeds one prompt but fits in the model's context budget (`options.maxBytes`),
 *   splits losslessly across sequential prompts (`<= chunkBytes` each) so agy never silently
 *   cuts the tail at {@link AGY_PROMPT_BYTES}.
 * - When it exceeds `options.maxBytes`, throws a `prompt is too long` context-overflow error
 *   so omp triggers compaction rather than silently discarding messages.
 * Tool calls appear in the agy-facing form recorded on their step; oversized arguments on
 * already-succeeded tool calls are capped to {@link REPLAY_TOOL_CALL_ARGS_MAX_BYTES} while
 * preserving metadata, failed calls, and pending calls verbatim.
 */
export function replayPrompts(replay: readonly Message[], options?: ReplayBudgetOptions): ContentBlock[][] {
	let split = replay.length;
	while (split > 0 && isInputMessage(replay[split - 1]!)) split--;
	const input = replay.slice(split).flatMap(message => (isInputMessage(message) ? inputBlocks(message) : []));
	if (split === 0) return chunkInputBlocks(input, options);
	const resumed = input.length === 0;
	if (resumed) input.push({ type: "text", text: prompt.render(resumeTurnTemplate, {}) });
	const calls = new Map<string, AntigravityCliToolCall>();
	const succeededToolCallIds = new Set<string>();
	for (const message of replay) {
		if (message.role === "toolResult") {
			if (!message.isError) succeededToolCallIds.add(message.toolCallId);
			continue;
		}
		if (message.role !== "assistant" || message.providerPayload?.type !== "antigravityCli") continue;
		const call = message.providerPayload.call;
		const id = message.content.find(part => part.type === "toolCall")?.id;
		if (call && id) calls.set(id, call);
	}
	const history = replay.slice(0, split).flatMap(message => historyBlocks(message, calls, succeededToolCallIds));
	const open: ContentBlock = { type: "text", text: prompt.render(transcriptTemplate) };
	const close: ContentBlock = { type: "text", text: "## End of earlier conversation" };
	const limit = options?.chunkBytes ?? SINGLE_PROMPT_BUDGET;
	const totalBytes = blockBytes([open, ...history, close, ...input]);
	if (options?.maxBytes !== undefined && totalBytes > options.maxBytes) {
		throw contextOverflowError("replayed transcript", totalBytes, options.maxBytes);
	}
	if (totalBytes <= limit) return [[open, ...history, close, ...input]];

	const bodyLimit = Math.max(256, limit - CHUNK_FRAMING_RESERVE);
	const historyParts = packBlocks(history, bodyLimit);
	const totalHistory = historyParts.length;
	const lastHistory = historyParts[totalHistory - 1]!;
	const finalHeader: ContentBlock =
		totalHistory > 1
			? {
					type: "text",
					text: prompt.render(transcriptFinalTemplate, { part: totalHistory, total: totalHistory }),
				}
			: open;
	if (resumed || (totalHistory > 1 && blockBytes([finalHeader, ...lastHistory, close, ...input]) <= limit)) {
		const prompts: ContentBlock[][] = [];
		for (let index = 0; index < totalHistory - 1; index++) {
			prompts.push([
				{
					type: "text",
					text: prompt.render(transcriptChunkTemplate, { part: index + 1, total: totalHistory, multi: true }),
				},
				...historyParts[index]!,
			]);
		}
		prompts.push([finalHeader, ...lastHistory, close, ...input]);
		return prompts;
	}

	const prompts: ContentBlock[][] = [];
	for (let index = 0; index < totalHistory; index++) {
		const header: ContentBlock = {
			type: "text",
			text: prompt.render(transcriptChunkTemplate, {
				part: index + 1,
				total: totalHistory,
				multi: totalHistory > 1,
			}),
		};
		const tail = index === totalHistory - 1 ? [close] : [];
		prompts.push([header, ...historyParts[index]!, ...tail]);
	}
	return [...prompts, ...chunkInputBlocks(input, { chunkBytes: limit })];
}

function contextOverflowError(kind: string, totalBytes: number, maxBytes: number): Error {
	return new Error(
		`prompt is too long: ${kind} (${totalBytes} bytes) exceeds Antigravity CLI context budget (${maxBytes} bytes)`,
	);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
	if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
	const proto = Object.getPrototypeOf(value);
	return proto === Object.prototype || proto === null;
}

function elideReplayToolCallStrings(value: unknown): unknown {
	if (typeof value === "string") {
		const bytes = Buffer.byteLength(value, "utf8");
		return bytes > REPLAY_TOOL_CALL_FIELD_MAX_BYTES
			? `[omitted ${bytes} bytes; ${REPLAY_TOOL_CALL_SUCCEEDED_NOTE}]`
			: value;
	}
	if (Array.isArray(value)) {
		return value.map(item => elideReplayToolCallStrings(item));
	}
	if (isPlainObject(value)) {
		const out: Record<string, unknown> = {};
		for (const [key, entry] of Object.entries(value)) {
			out[key] = elideReplayToolCallStrings(entry);
		}
		return out;
	}
	return value;
}

function formatReplayToolCallArguments(args: unknown, succeeded: boolean): string {
	const raw = stableStringifyJson(args);
	const rawBytes = Buffer.byteLength(raw, "utf8");
	if (!succeeded || rawBytes <= REPLAY_TOOL_CALL_ARGS_MAX_BYTES) return raw;

	const elided = stableStringifyJson(elideReplayToolCallStrings(args));
	if (Buffer.byteLength(elided, "utf8") <= REPLAY_TOOL_CALL_ARGS_MAX_BYTES) return elided;

	const fallback = stableStringifyJson({
		_omittedBytes: rawBytes,
		_note: REPLAY_TOOL_CALL_SUCCEEDED_NOTE,
	});
	if (!isPlainObject(args)) return fallback;

	const summary: Record<string, unknown> = {};
	for (const [key, value] of Object.entries(args)) {
		if (
			typeof value === "boolean" ||
			typeof value === "number" ||
			(typeof value === "string" && Buffer.byteLength(value, "utf8") <= REPLAY_TOOL_CALL_FIELD_MAX_BYTES)
		) {
			summary[key] = value;
		}
	}
	summary._omittedBytes = rawBytes;
	summary._note = REPLAY_TOOL_CALL_SUCCEEDED_NOTE;
	const summarized = stableStringifyJson(summary);
	return Buffer.byteLength(summarized, "utf8") <= REPLAY_TOOL_CALL_ARGS_MAX_BYTES ? summarized : fallback;
}

/** One message as labelled blocks; `calls` maps a tool call id to the form agy received it in. */
function historyBlocks(
	message: Message,
	calls: ReadonlyMap<string, AntigravityCliToolCall>,
	succeededToolCallIds: ReadonlySet<string>,
): ContentBlock[] {
	const tag = message.role === "toolResult" ? "tool_result" : message.role;
	const attrs =
		message.role === "toolResult"
			? ` id=${JSON.stringify(message.toolCallId)} name=${JSON.stringify(calls.get(message.toolCallId)?.name ?? message.toolName)} error=${message.isError}`
			: "";
	const blocks: ContentBlock[] = [{ type: "text", text: `<${tag}${attrs}>` }];
	if (typeof message.content === "string") blocks.push({ type: "text", text: message.content });
	else
		for (const part of message.content) {
			switch (part.type) {
				case "text":
					blocks.push({ type: "text", text: part.text });
					break;
				case "image":
					blocks.push({ type: "image", data: part.data, mimeType: part.mimeType });
					break;
				case "thinking":
					blocks.push({ type: "text", text: `<thinking>${part.thinking}</thinking>` });
					break;
				case "toolCall": {
					const call = calls.get(part.id) ?? part;
					const argsJson = formatReplayToolCallArguments(call.arguments, succeededToolCallIds.has(part.id));
					blocks.push({
						type: "text",
						text: `<tool_call id=${JSON.stringify(part.id)} name=${JSON.stringify(call.name)}>${argsJson}</tool_call>`,
					});
					break;
				}
			}
		}
	blocks.push({ type: "text", text: `</${tag}>` });
	return blocks;
}

/** Pack blocks sequentially into chunks `<= maxBytes`, splitting oversized text blocks on UTF-8 boundaries. */
function packBlocks(blocks: readonly ContentBlock[], maxBytes: number): ContentBlock[][] {
	const chunks: ContentBlock[][] = [];
	let current: ContentBlock[] = [];
	let currentBytes = 0;
	const minSlice = Math.min(MIN_SPLIT_SLICE_BYTES, Math.max(4, Math.floor(maxBytes / 4)));
	const flush = () => {
		if (current.length === 0) return;
		chunks.push(current);
		current = [];
		currentBytes = 0;
	};
	for (const block of blocks) {
		if (block.type !== "text") {
			if (current.length > 0 && currentBytes + IMAGE_BLOCK_BYTES > maxBytes) flush();
			current.push(block);
			currentBytes += IMAGE_BLOCK_BYTES;
			continue;
		}
		const buf = Buffer.from(block.text, "utf8");
		if (currentBytes + buf.length <= maxBytes) {
			current.push(block);
			currentBytes += buf.length;
			continue;
		}
		if (buf.length <= maxBytes) {
			flush();
			current.push(block);
			currentBytes = buf.length;
			continue;
		}
		let offset = 0;
		while (offset < buf.length) {
			let room = maxBytes - currentBytes;
			if (current.length > 0 && room < minSlice && buf.length - offset > room) {
				flush();
				room = maxBytes;
			}
			if (buf.length - offset <= room) {
				current.push({ type: "text", text: buf.subarray(offset).toString("utf8") });
				currentBytes += buf.length - offset;
				break;
			}
			const end = splitUtf8Head(buf, offset, room);
			current.push({ type: "text", text: buf.subarray(offset, end).toString("utf8") });
			flush();
			offset = end;
		}
	}
	flush();
	return chunks;
}

/** Find a valid UTF-8 split point in `(offset, offset + maxBytes]`, preferring a trailing newline. */
function splitUtf8Head(buf: Buffer, offset: number, maxBytes: number): number {
	let end = Math.min(offset + maxBytes, buf.length);
	if (end >= buf.length) return buf.length;
	while (end > offset && (buf[end]! & 0xc0) === 0x80) end--;
	if (end <= offset) {
		end = offset + 1;
		while (end < buf.length && (buf[end]! & 0xc0) === 0x80) end++;
		return end;
	}
	const minNewline = offset + Math.floor((end - offset) * 0.75);
	for (let index = end - 1; index >= minNewline; index--) {
		if (buf[index] === 0x0a) return index + 1;
	}
	return end;
}

export function blockBytes(blocks: readonly ContentBlock[]): number {
	let total = 0;
	for (const block of blocks) total += block.type === "text" ? Buffer.byteLength(block.text) : IMAGE_BLOCK_BYTES;
	return total;
}

/**
 * Largest UTF-8 text payload a tool result sends inline in its MCP reply. agy offloads MCP results
 * over 10,240 bytes to a file; the margin covers its per-part framing.
 */
export const MCP_INLINE_TEXT_BYTES = 8 * 1024;

/** Default per-tool UTF-8 byte budgets for text tool results entering agy (`antigravity-acp`). */
export const AGY_TOOL_RESULT_TEXT_BUDGETS: Readonly<Record<string, number>> = {
	read: 6 * 1024,
	bash: 6 * 1024,
	eval: 6 * 1024,
	wait: 3 * 1024,
	grep: 4 * 1024,
};

/** Default UTF-8 byte budget for tools without an explicit entry in {@link AGY_TOOL_RESULT_TEXT_BUDGETS}. */
export const AGY_DEFAULT_TOOL_RESULT_TEXT_BYTES = 6 * 1024;

/** Maps agy-facing bridged tool names onto their canonical omp tool budget keys. */
const AGY_TOOL_BUDGET_ALIASES: Readonly<Record<string, string>> = {
	read_file: "read",
	list_dir: "read",
	read_url_content: "read",
	run_command: "bash",
	grep_search: "grep",
};

const STATUS_NOTICE_LINE =
	/^(?:\[(?:exit code -?\d+|timed out(?:\b[^\]]*)?|timeout clamped:[^\]]*|output incomplete:[^\]]*|not ready:[^\]]*)\]|(?:command\s+)?(?:exited with (?:code|status)\s+-?\d+|exit (?:code|status):\s*-?\d+|timed out(?:\b.*)?))$/i;
const TRAILING_RAW_OUTPUT_LINE = /^\[raw output:\s*(local:\/\/\d+\.log)(?::raw)?\]$/i;
const TRAILING_READ_FULL_LINE = /\b(?:Read|See)\s+(local:\/\/\d+\.log)\s+for full (?:output|report)\b/i;
const TRAILING_FULL_OUTPUT_LINE = /^(?:Full output|Saved artifact):\s*(local:\/\/\d+\.log)\s*$/i;

/** Options controlling provider-scoped capping and artifact recovery for tool results delivered to agy. */
export interface ToolResultDeliveryOptions {
	/** Explicit UTF-8 byte cap override for this delivery. */
	maxBytes?: number;
	/** Per-tool UTF-8 byte budget overrides keyed by omp or agy tool name. */
	budgets?: Readonly<Record<string, number>>;
	/** Override the MCP inline offload threshold (defaults to {@link MCP_INLINE_TEXT_BYTES}). */
	mcpInlineBytes?: number;
	/** Pre-persisted recoverable reference (e.g. `local://N.log` or spill file path) holding the complete output. */
	artifactRef?: string;
	/** Synchronous fallback persistence hook invoked only when text exceeds budget and no artifact ref exists. */
	spill?: (fullText: string) => string | undefined;
}

/** Inspection summary of a tool result's text size against its agy inline budget. */
export interface ToolResultBudgetInspection {
	budget: number;
	textBytes: number;
	exceedsBudget: boolean;
	fullText: string;
	existingArtifactRef?: string;
}

/** Resolve the UTF-8 inline text budget for a tool result entering agy. */
export function resolveToolResultTextBudget(
	toolName: string,
	agyName?: string,
	overrides?: Readonly<Record<string, number>>,
): number {
	const candidates = [
		agyName,
		agyName ? AGY_TOOL_BUDGET_ALIASES[agyName] : undefined,
		toolName,
		AGY_TOOL_BUDGET_ALIASES[toolName],
	];
	for (const candidate of candidates) {
		if (!candidate) continue;
		const override = overrides?.[candidate];
		if (override !== undefined && Number.isFinite(override) && override > 0) return Math.floor(override);
	}
	for (const candidate of candidates) {
		if (!candidate) continue;
		const budget = AGY_TOOL_RESULT_TEXT_BUDGETS[candidate];
		if (budget !== undefined) return budget;
	}
	return AGY_DEFAULT_TOOL_RESULT_TEXT_BYTES;
}

/** Extract an existing complete spill/artifact reference from tool result metadata or trailing spill footers. */
export function extractExistingArtifactRef(result: ToolResultMessage, fullText: string): string | undefined {
	const details = result.details;
	if (isRecord(details)) {
		const meta = details.meta;
		if (isRecord(meta) && !meta.artifactError) {
			const truncation = meta.truncation;
			if (
				isRecord(truncation) &&
				typeof truncation.artifactId === "string" &&
				truncation.artifactId.length > 0 &&
				!(typeof truncation.artifactElidedBytes === "number" && truncation.artifactElidedBytes > 0)
			) {
				return spillUrl(truncation.artifactId);
			}
			const minimized = meta.minimized;
			if (isRecord(minimized) && typeof minimized.artifactId === "string" && minimized.artifactId.length > 0) {
				return spillUrl(minimized.artifactId);
			}
		}
		if (typeof details.artifactId === "string" && details.artifactId.length > 0 && !details.artifactError) {
			return spillUrl(details.artifactId);
		}
	}
	return extractTrailingSpillUrl(fullText);
}

function extractTrailingSpillUrl(text: string): string | undefined {
	if (!text.includes("local://")) return undefined;
	const lines = text.split("\n");
	let inspected = 0;
	for (let index = lines.length - 1; index >= 0 && inspected < 6; index--) {
		const trimmed = lines[index]!.trim();
		if (trimmed.length === 0) continue;
		inspected++;
		const rawMatch = TRAILING_RAW_OUTPUT_LINE.exec(trimmed);
		if (rawMatch) return rawMatch[1];
		const readMatch = TRAILING_READ_FULL_LINE.exec(trimmed);
		if (readMatch) return readMatch[1];
		const fullMatch = TRAILING_FULL_OUTPUT_LINE.exec(trimmed);
		if (fullMatch) return fullMatch[1];
	}
	return undefined;
}

function extractTrailingStatusLines(text: string): { body: string; statusLines: string[] } {
	const lines = text.split("\n");
	const statusLines: string[] = [];
	let end = lines.length;
	let peeled = false;
	for (let index = lines.length - 1; index >= 0 && statusLines.length < 8; index--) {
		const line = lines[index]!;
		const trimmed = line.trim();
		if (trimmed.length === 0) {
			if (peeled) end = index;
			continue;
		}
		if (STATUS_NOTICE_LINE.test(trimmed)) {
			statusLines.unshift(line);
			end = index;
			peeled = true;
			continue;
		}
		if (TRAILING_RAW_OUTPUT_LINE.test(trimmed)) {
			end = index;
			peeled = true;
			continue;
		}
		break;
	}
	if (!peeled) return { body: text, statusLines: [] };
	while (end > 0 && lines[end - 1]!.trim().length === 0) end--;
	return { body: lines.slice(0, end).join("\n"), statusLines };
}

function sliceHeadUtf8(buf: Buffer, maxBytes: number): { text: string; bytes: number; end: number } {
	if (maxBytes <= 0 || buf.length === 0) return { text: "", bytes: 0, end: 0 };
	if (buf.length <= maxBytes) return { text: buf.toString("utf8"), bytes: buf.length, end: buf.length };
	let end = maxBytes;
	while (end > 0 && (buf[end]! & 0xc0) === 0x80) end--;
	const minNewline = Math.floor(end * 0.5);
	for (let index = end - 1; index >= minNewline; index--) {
		if (buf[index] === 0x0a) {
			end = index;
			break;
		}
	}
	while (end > 0 && buf[end - 1] === 0x0a) end--;
	return { text: buf.subarray(0, end).toString("utf8"), bytes: end, end };
}

function sliceTailUtf8(
	buf: Buffer,
	maxBytes: number,
	minStart: number,
): { text: string; bytes: number; start: number } {
	if (maxBytes <= 0 || buf.length === 0) return { text: "", bytes: 0, start: buf.length };
	let start = Math.max(minStart, buf.length - maxBytes);
	if (start >= buf.length) return { text: "", bytes: 0, start: buf.length };
	while (start < buf.length && (buf[start]! & 0xc0) === 0x80) start++;
	const maxNewline = start + Math.floor((buf.length - start) * 0.5);
	for (let index = start; index < maxNewline; index++) {
		if (buf[index] === 0x0a) {
			start = index + 1;
			break;
		}
	}
	while (start < buf.length && buf[start] === 0x0a) start++;
	return { text: buf.subarray(start).toString("utf8"), bytes: buf.length - start, start };
}

/**
 * Cap an oversized tool result's text to `budget` UTF-8 bytes using a UTF-8-safe head+tail slice,
 * preserving leading/trailing exit status and timeout notices and attaching a clear truncation
 * notice with any recoverable artifact reference.
 */
export function capToolResultText(
	fullText: string,
	budget: number,
	toolLabel: string,
	artifactRef?: string,
): { text: string; bytes: number; truncated: boolean } {
	const totalBytes = Buffer.byteLength(fullText, "utf8");
	if (budget <= 0 || totalBytes <= budget) return { text: fullText, bytes: totalBytes, truncated: false };

	const { body, statusLines } = extractTrailingStatusLines(fullText);
	const firstNl = body.indexOf("\n");
	const firstLine = firstNl >= 0 ? body.slice(0, firstNl) : body;
	const leadingStatus = STATUS_NOTICE_LINE.test(firstLine.trim()) ? firstLine : undefined;
	const leadingStatusBytes = leadingStatus ? Buffer.byteLength(leadingStatus, "utf8") : 0;

	const refClause = artifactRef ? ` Full output: ${artifactRef}` : "";
	const notice = `[Output truncated from ${totalBytes} bytes to fit ${budget}-byte antigravity-acp limit for ${toolLabel}.${refClause}]`;
	const suffix = [...statusLines, notice].join("\n");
	const suffixBytes = Buffer.byteLength(suffix, "utf8");

	if (suffixBytes >= budget) {
		const text = leadingStatus && !statusLines.includes(leadingStatus) ? `${leadingStatus}\n${suffix}` : suffix;
		return { text, bytes: Buffer.byteLength(text, "utf8"), truncated: true };
	}

	const availableBytes = budget - suffixBytes - 1;
	const bodyBuf = Buffer.from(body, "utf8");
	if (bodyBuf.length <= availableBytes) {
		const text = body.length > 0 ? `${body}\n${suffix}` : suffix;
		return { text, bytes: Buffer.byteLength(text, "utf8"), truncated: true };
	}

	const maxMarker = `\n[… ${totalBytes} bytes elided …]\n`;
	const maxMarkerBytes = Buffer.byteLength(maxMarker, "utf8");

	if (availableBytes <= maxMarkerBytes + 32) {
		const headLimit = Math.max(availableBytes, leadingStatusBytes);
		const head = sliceHeadUtf8(bodyBuf, Math.min(availableBytes, headLimit));
		const text = head.text.length > 0 ? `${head.text}\n${suffix}` : suffix;
		return { text, bytes: Buffer.byteLength(text, "utf8"), truncated: true };
	}

	const bodyBudget = availableBytes - maxMarkerBytes;
	const headBudget = Math.max(Math.floor(bodyBudget * 0.6), Math.min(bodyBudget, leadingStatusBytes));
	const tailBudget = Math.max(0, bodyBudget - headBudget);

	const head = sliceHeadUtf8(bodyBuf, headBudget);
	const tail = sliceTailUtf8(bodyBuf, tailBudget, head.end);
	const elidedBytes = Math.max(0, bodyBuf.length - head.bytes - tail.bytes);
	const markerText = `[… ${elidedBytes} bytes elided …]`;

	let text: string;
	if (head.text.length > 0 && tail.text.length > 0) {
		text = `${head.text}\n${markerText}\n${tail.text}\n${suffix}`;
	} else if (head.text.length > 0) {
		text = `${head.text}\n${markerText}\n${suffix}`;
	} else if (tail.text.length > 0) {
		text = `${markerText}\n${tail.text}\n${suffix}`;
	} else {
		text = suffix;
	}
	return { text, bytes: Buffer.byteLength(text, "utf8"), truncated: true };
}

/** Measure a tool result against its agy inline budget and locate any existing artifact pointer. */
export function inspectToolResultForBudget(
	result: ToolResultMessage,
	name: string,
	options?: Pick<ToolResultDeliveryOptions, "maxBytes" | "budgets">,
): ToolResultBudgetInspection {
	const texts: string[] = [];
	let textBytes = 0;
	for (const part of flattenFallbackMediaBlocks(result.content)) {
		if (part.type === "text") {
			texts.push(part.text);
			textBytes += Buffer.byteLength(part.text, "utf8");
		}
	}
	const budget = options?.maxBytes ?? resolveToolResultTextBudget(result.toolName, name, options?.budgets);
	const exceedsBudget = textBytes > budget;
	const fullText = exceedsBudget ? texts.join("\n") : "";
	const existingArtifactRef = exceedsBudget ? extractExistingArtifactRef(result, fullText) : undefined;
	return { budget, textBytes, exceedsBudget, fullText, existingArtifactRef };
}

/**
 * Guard an {@link McpToolOutput} before `McpBridge` writes a `tools/call` reply.
 * Outputs within budget pass through unchanged; oversized text is capped while preserving
 * `isError`, image blocks, and status/timeout notices.
 */
export function capMcpToolOutput(
	toolName: string,
	output: McpToolOutput,
	options?: Pick<ToolResultDeliveryOptions, "maxBytes" | "budgets" | "artifactRef" | "spill">,
): McpToolOutput {
	const texts: string[] = [];
	const images: Extract<McpContent, { type: "image" }>[] = [];
	let textBytes = 0;
	for (const part of output.content) {
		if (part.type === "image") {
			images.push(part);
		} else {
			texts.push(part.text);
			textBytes += Buffer.byteLength(part.text, "utf8");
		}
	}
	const limit =
		options?.maxBytes ??
		Math.min(resolveToolResultTextBudget(toolName, toolName, options?.budgets), MCP_INLINE_TEXT_BYTES);
	if (textBytes <= limit) return output;
	const fullText = texts.join("\n");
	const artifactRef = options?.artifactRef ?? extractTrailingSpillUrl(fullText) ?? options?.spill?.(fullText);
	const capped = capToolResultText(fullText, limit, toolName, artifactRef);
	return {
		content: [{ type: "text", text: capped.text }, ...images],
		...(output.isError !== undefined ? { isError: output.isError } : {}),
	};
}

/**
 * Supply the actual delayed result only after agy's old prompt has confirmed cancellation.
 * `name` is the tool name agy called.
 */
export function lateToolResultPrompt(
	result: ToolResultMessage,
	name: string,
	options?: ToolResultDeliveryOptions,
): ContentBlock[] {
	const texts: string[] = [];
	const images: ImageContent[] = [];
	let textBytes = 0;
	for (const part of flattenFallbackMediaBlocks(result.content)) {
		if (part.type === "image") {
			images.push(part);
		} else {
			texts.push(part.text);
			textBytes += Buffer.byteLength(part.text, "utf8");
		}
	}
	const budget = options?.maxBytes ?? resolveToolResultTextBudget(result.toolName, name, options?.budgets);
	const header: ContentBlock = {
		type: "text",
		text: prompt.render(lateToolResultTemplate, { toolName: name, isError: result.isError }),
	};
	if (textBytes <= budget) {
		return [header, ...contentBlocks(result.content), { type: "text", text: "</tool_result>" }];
	}
	const fullText = texts.join("\n");
	const artifactRef =
		options?.artifactRef ?? extractExistingArtifactRef(result, fullText) ?? options?.spill?.(fullText);
	const capped = capToolResultText(fullText, budget, name, artifactRef);
	return [header, { type: "text", text: capped.text }, ...images, { type: "text", text: "</tool_result>" }];
}

/** How one tool result reaches agy: the MCP reply plus ACP prompt blocks sent ahead of it. */
export interface ToolResultDelivery {
	mcp: McpToolOutput;
	prompt: ContentBlock[];
}

/**
 * Split a tool result between its MCP reply and ACP prompt blocks while enforcing the
 * provider-scoped per-tool inline text budget on both paths. Small results pass through
 * unchanged; oversized text is capped with a truncation notice and recoverable artifact
 * pointer while preserving images, `isError`, exit status, and timeout notices. `name` is
 * the tool name agy called.
 */
export function toolResultDelivery(
	result: ToolResultMessage,
	name: string,
	options?: ToolResultDeliveryOptions,
): ToolResultDelivery {
	const texts: McpContent[] = [];
	const images: ImageContent[] = [];
	let textBytes = 0;
	for (const part of flattenFallbackMediaBlocks(result.content)) {
		if (part.type === "image") {
			images.push(part);
		} else {
			texts.push({ type: "text", text: part.text });
			textBytes += Buffer.byteLength(part.text, "utf8");
		}
	}
	const budget = options?.maxBytes ?? resolveToolResultTextBudget(result.toolName, name, options?.budgets);
	const mcpInlineLimit = options?.mcpInlineBytes ?? MCP_INLINE_TEXT_BYTES;

	if (textBytes <= budget) {
		const whole = textBytes > mcpInlineLimit;
		if (!whole && images.length === 0) return { mcp: { content: texts, isError: result.isError }, prompt: [] };
		const attrs = { toolName: name, isError: result.isError, whole, capped: false };
		const reference: McpContent = { type: "text", text: prompt.render(toolResultReferenceTemplate, attrs) };
		return {
			mcp: { content: whole ? [reference] : [...texts, reference], isError: result.isError },
			prompt: [
				{ type: "text", text: prompt.render(toolResultBlockTemplate, attrs) },
				...contentBlocks(whole ? result.content : images),
				{ type: "text", text: "</tool_result>" },
			],
		};
	}

	const fullText = texts.map(part => (part.type === "text" ? part.text : "")).join("\n");
	const artifactRef =
		options?.artifactRef ?? extractExistingArtifactRef(result, fullText) ?? options?.spill?.(fullText);

	const imageRefText =
		images.length > 0 ? prompt.render(toolResultReferenceTemplate, { whole: false, capped: true }) : "";
	const imageRefBytes = imageRefText ? Buffer.byteLength(imageRefText, "utf8") : 0;
	const willStayInlineWithImages = images.length > 0 && budget <= mcpInlineLimit;
	const textCapBudget = willStayInlineWithImages && budget > imageRefBytes + 128 ? budget - imageRefBytes : budget;

	const capped = capToolResultText(fullText, textCapBudget, name, artifactRef);
	const cappedBlock: McpContent = { type: "text", text: capped.text };
	const whole = capped.bytes + imageRefBytes > mcpInlineLimit;

	if (!whole && images.length === 0) {
		return { mcp: { content: [cappedBlock], isError: result.isError }, prompt: [] };
	}
	const attrs = { toolName: name, isError: result.isError, whole, capped: true };
	const reference: McpContent = {
		type: "text",
		text: whole ? prompt.render(toolResultReferenceTemplate, attrs) : imageRefText,
	};
	return {
		mcp: { content: whole ? [reference] : [cappedBlock, reference], isError: result.isError },
		prompt: [
			{ type: "text", text: prompt.render(toolResultBlockTemplate, attrs) },
			...(whole ? [{ type: "text" as const, text: capped.text }, ...images] : images),
			{ type: "text", text: "</tool_result>" },
		],
	};
}

/** ACP input preserves text/image ordering and the complete image bytes. */
export function inputBlocks(message: InputMessage): ContentBlock[] {
	return contentBlocks(message.content);
}

/** Whether a transcript message can be sent directly as ACP user input. */
export function isInputMessage(message: Message): message is InputMessage {
	return message.role === "user" || message.role === "developer";
}

function contentBlocks(content: string | readonly UserContentBlock[]): ContentBlock[] {
	if (typeof content === "string") return [{ type: "text", text: content }];
	return flattenFallbackMediaBlocks(content).map(part =>
		part.type === "text"
			? { type: "text", text: part.text }
			: { type: "image", data: part.data, mimeType: part.mimeType },
	);
}

const SHAKE_BLOCK_SENTINEL = "\0<shake-block>\0";
const SHAKE_PLACEHOLDER_LINE = /^\[shaken ~\d+ tokens(?: — recover: ([^\s]+) \(region [1-9]\d*\))?\]$/;
const SHAKE_COMPACT_FOOTER_LINE =
	/^\[… \d+ lines? compacted \(~\d+ tokens\)(?: — recover: ([^\s]+) \(region [1-9]\d*\))?\]$/;

function isValidRecoveryRef(ref: string | undefined): boolean {
	if (ref === undefined) return true;
	const id = parseSpillUrl(ref);
	return id !== undefined && ref === spillUrl(id);
}

/**
 * Normalize shake-eligible fenced/XML blocks and their in-place shake placeholders or
 * compaction footers to a single sentinel, while preserving all surrounding text verbatim.
 */
function canonicalizeShakeText(text: string): string {
	const ranges = shakeBlockRanges(text);
	let normalized = text;
	if (ranges.length > 0) {
		const chunks: string[] = [];
		let cursor = 0;
		for (const range of ranges) {
			chunks.push(text.slice(cursor, range.start), SHAKE_BLOCK_SENTINEL);
			cursor = range.end;
		}
		chunks.push(text.slice(cursor));
		normalized = chunks.join("");
	}
	if (!normalized.includes("[shaken ~") && !normalized.includes("compacted (~")) return normalized;
	const lines = normalized.split("\n");
	const out: string[] = [];
	for (const line of lines) {
		const hasCr = line.endsWith("\r");
		const trimmedCr = hasCr ? line.slice(0, -1) : line;
		const placeholder = SHAKE_PLACEHOLDER_LINE.exec(trimmedCr);
		if (placeholder && isValidRecoveryRef(placeholder[1])) {
			out.push(hasCr ? `${SHAKE_BLOCK_SENTINEL}\r` : SHAKE_BLOCK_SENTINEL);
			continue;
		}
		const footer = SHAKE_COMPACT_FOOTER_LINE.exec(trimmedCr);
		if (footer && isValidRecoveryRef(footer[1]) && out.at(-1)?.replace(/\r$/, "") === SHAKE_BLOCK_SENTINEL) {
			continue;
		}
		out.push(line);
	}
	return out.join("\n");
}

function exactMessageDigest(message: Message, parts: readonly LedgerPart[]): string {
	const payload =
		message.role === "toolResult"
			? {
					role: message.role,
					toolCallId: message.toolCallId,
					toolName: message.toolName,
					isError: message.isError,
					parts,
				}
			: { role: message.role, parts };
	return new Bun.SHA256().update(stableStringifyJson(payload)).digest("hex");
}

function messageContent(message: Message): unknown {
	switch (message.role) {
		case "toolResult":
			return { role: message.role, toolCallId: message.toolCallId, toolName: message.toolName };
		case "assistant":
			if (message.api === "antigravity-acp")
				return {
					role: message.role,
					toolCalls: message.content.flatMap(part =>
						part.type === "toolCall" ? [{ id: part.id, name: part.name }] : [],
					),
				};
			break;
	}
	if (typeof message.content === "string") {
		return { role: message.role, content: [{ type: "text", text: canonicalizeShakeText(message.content) }] };
	}
	let start = 0;
	let end = message.content.length;
	const hasImage = message.content.some(part => part.type === "image");
	const last = message.content[end - 1];
	if (!hasImage && last?.type === "text" && last.text === PROVIDER_IMAGE_OMISSION_TEXT) {
		end--;
	} else {
		while (end > start) {
			const tail = message.content[end - 1]!;
			if (tail.type !== "text" || parseProviderImageOmission(tail.text) === undefined) break;
			end--;
		}
		while (start < end) {
			const head = message.content[start]!;
			if (head.type !== "text" || parseProviderImageOmission(head.text) === undefined) break;
			start++;
		}
	}
	const content: unknown[] = [];
	for (let index = start; index < end; index++) {
		const part = message.content[index]!;
		switch (part.type) {
			case "text":
				content.push({ type: part.type, text: canonicalizeShakeText(part.text) });
				break;
			case "toolCall":
				content.push({ type: part.type, id: part.id, name: part.name, arguments: part.arguments });
				break;
			// Images, thinking, and opaque provider blocks are excluded from the structural
			// checkpoint digest so local image clamping and thinking elision preserve restore.
		}
	}
	return { role: message.role, content };
}

function ledgerParts(message: Message): LedgerPart[] {
	if (typeof message.content === "string") return [{ type: "text", text: message.content }];
	const parts: LedgerPart[] = [];
	for (const part of message.content) {
		switch (part.type) {
			case "text":
				parts.push({ type: "text", text: part.text });
				break;
			case "thinking":
				parts.push({ type: "thinking", value: part.thinking });
				break;
			case "image":
				parts.push({
					type: "image",
					value: new Bun.SHA256().update(part.mimeType).update("\n").update(part.data).digest("hex"),
				});
				break;
			case "toolCall":
				parts.push({
					type: "toolCall",
					value: stableStringifyJson({ id: part.id, name: part.name, arguments: part.arguments }),
				});
				break;
		}
	}
	return parts;
}

function imageOmissions(parts: LedgerPart[]): { parts: LedgerPart[]; omitted: number | "all" } {
	let start = 0;
	let end = parts.length;
	const last = parts[end - 1];
	if (
		last?.type === "text" &&
		last.text === PROVIDER_IMAGE_OMISSION_TEXT &&
		!parts.some(part => part.type === "image")
	) {
		return { parts: parts.slice(0, -1), omitted: "all" };
	}
	let omitted = 0;
	while (end > start) {
		const tail = parts[end - 1]!;
		const count = tail.type === "text" ? parseProviderImageOmission(tail.text) : undefined;
		if (count === undefined) break;
		omitted += count;
		end--;
	}
	while (start < end) {
		const head = parts[start]!;
		const count = head.type === "text" ? parseProviderImageOmission(head.text) : undefined;
		if (count === undefined) break;
		omitted += count;
		start++;
	}
	return { parts: start === 0 && end === parts.length ? parts : parts.slice(start, end), omitted };
}

/** Match retained parts in order; an image may disappear only when accompanied by a clamp marker. */
function matchesParts(
	candidate: readonly LedgerPart[],
	original: readonly LedgerPart[],
	{ allowTextElision, allowImageOmission }: { allowTextElision: boolean; allowImageOmission?: boolean },
): number | undefined {
	const dropThinking = !candidate.some(part => part.type === "thinking");
	let cursor = 0;
	let dropped = 0;
	for (const prior of original) {
		const current = candidate[cursor];
		if (prior.type === "text") {
			if (current?.type !== "text") return undefined;
			if (current.text !== prior.text && (!allowTextElision || !matchesShakenText(prior.text, current.text))) {
				return undefined;
			}
		} else if (current?.type !== prior.type || current.value !== prior.value) {
			if (prior.type === "thinking" && dropThinking) continue;
			if (prior.type !== "image" || !allowImageOmission) return undefined;
			dropped++;
			continue;
		}
		cursor++;
	}
	return cursor === candidate.length ? dropped : undefined;
}
