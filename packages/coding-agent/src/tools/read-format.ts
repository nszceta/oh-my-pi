import { type ElidedRange, formatSingleLine } from "./details/read";
import * as path from "node:path";
import type { AgentToolContext, AgentToolResult } from "@oh-my-pi/pi-agent-core";
import { countNewlines } from "@oh-my-pi/pi-utils";
import { getEditStore } from "../edit/store";
import { formatHashlineHeader, formatNumberedLines, splitAddressableFileLines } from "./hashline-format";
import { normalizeToLF } from "../edit/normalize";
import { isMarkdownPath } from "../utils/lang-from-path";
import type { ToolSession } from "../sdk";
import {
	DEFAULT_MAX_BYTES,
	DEFAULT_MAX_LINES,
	noTruncResult,
	saveOutputArtifact,
	type TruncationResult,
	truncateHead,
	truncateHeadBytes,
} from "./streaming-output";
import {
	buildLineEntriesWithBlockContext,
	type LineEntry,
	lineEntriesToPlainText,
	spansCoverEveryLine,
	warmBlockContext,
} from "../utils/block-context";
import { type FileDisplayMode, resolveFileDisplayMode } from "../utils/file-display-mode";
import { formatPathRelativeToCwd } from "./path-utils";
import { type LineRange } from "./line-ranges";
import type { ReadToolDetails, ReadTruncationStats } from "./details/read";
import { isRawSelector, type ParsedSelector, resolveTailSelector, selToOffsetLimit } from "./read-selector";
import { formatBytes } from "@oh-my-pi/pi-utils";
import { shortenPath } from "../utils/render-utils";
import { ToolError } from "./tool-errors";
import { formatFullOutputReference } from "./output-meta-format";
import { resolveArtifactSpillThreshold, resolveInlineByteCapBudget, type TruncationMetaInput } from "./output-meta";
import { toolResult } from "./tool-result";

import { cfgReadRenderMarkdown } from "./settings";

export function toReadTruncationStats(result: TruncationResult): ReadTruncationStats {
	const { content: _content, ...stats } = result;
	return stats;
}

/** Keep descriptive diagnostics out of raw source text while retaining them in the result. */
export function appendReadNotice(text: string, notice: string, details: ReadToolDetails, separator = "\n"): string {
	if (details.raw) {
		(details.notes ??= []).push(notice);
		return text;
	}
	return text ? `${text}${separator}${notice}` : notice;
}

/** Like {@link appendReadNotice}, except a model-facing read whose ranges all miss a non-empty source gets the notice as its body, raw or not. */
export function appendReadBoundsNotice(
	text: string,
	notice: string,
	details: ReadToolDetails,
	allPastNonEmptySource: boolean,
	programmatic = false,
): string {
	return allPastNonEmptySource && !programmatic ? notice : appendReadNotice(text, notice, details);
}

/** Carry raw mode through readers that pass suffix-resolution metadata to the shared prefix emitter. */
export function markRawSuffixResolution(resolution: ReadToolDetails["suffixResolution"], raw: boolean): void {
	if (resolution && raw) resolution.raw = true;
}

function prependLineNumbers(text: string, startNum: number): string {
	const textLines = text.split("\n");
	return textLines.map((line, i) => `${startNum + i}|${line}`).join("\n");
}

export interface HashlineHeaderContext {
	header: string;
	tag: string;
	fullText?: string;
}

export function formatReadHashlineHeader(displayPath: string, tag: string): string {
	// In-workspace reads keep their workspace-relative path (e.g.
	// `src/settings.json`), not just the basename: collapsing to the bare name
	// made a header ambiguous whenever another same-named file exists at cwd —
	// the edit tool would resolve the bare name against cwd, hit the wrong
	// file, and reject the valid edit via the snapshot-tag guard (the authored
	// path exists, so Patcher's tag-path recovery never runs). The relative
	// path stays directly resolvable against cwd and names the file uniquely.
	// Out-of-workspace reads use an absolute displayPath; `shortenPath` keeps
	// `~/.claude/...` (round-trips through resolveToCwd's ~ expansion) instead
	// of leaking the full home path into the read output.
	const anchor = path.isAbsolute(displayPath) ? shortenPath(displayPath) : displayPath;
	return formatHashlineHeader(anchor, tag);
}

function recordFullHashlineContext(
	session: ToolSession,
	absolutePath: string | undefined,
	displayPath: string,
	fullText: string,
	sourceStartLine?: number,
): HashlineHeaderContext | undefined {
	if (!absolutePath || !path.isAbsolute(absolutePath)) return undefined;
	// An excerpt must never replace the backing file's full edit snapshot.
	const normalized = sourceStartLine === undefined ? normalizeToLF(fullText) : undefined;
	const tag =
		normalized === undefined
			? getEditStore(session).recordSnapshotFile(absolutePath)
			: getEditStore(session).recordSnapshot(absolutePath, normalized);
	if (!tag) return undefined;
	return {
		header: formatReadHashlineHeader(displayPath, tag),
		tag,
		fullText: normalized,
	};
}

export async function readHashlineHeaderContext(
	session: ToolSession,
	absolutePath: string,
	cwd: string,
	displayPath?: string,
): Promise<HashlineHeaderContext> {
	return hashlineHeaderContextForText(session, absolutePath, cwd, await Bun.file(absolutePath).text(), displayPath);
}

/**
 * {@link readHashlineHeaderContext} for a caller that already holds the file's
 * full text, so the file is not reopened just to hash it. Line endings are
 * normalized here, exactly as the reading variant does.
 */
export function hashlineHeaderContextForText(
	session: ToolSession,
	absolutePath: string,
	cwd: string,
	fullText: string,
	displayPath: string = formatPathRelativeToCwd(absolutePath, cwd),
): HashlineHeaderContext {
	const context = recordFullHashlineContext(session, absolutePath, displayPath, fullText);
	if (!context) throw new ToolError(`Cannot record hashline snapshot for non-absolute path: ${absolutePath}`);
	return context;
}

export function hashlineHeaderContext(displayPath: string, tag: string): HashlineHeaderContext {
	return { header: formatReadHashlineHeader(displayPath, tag), tag };
}

export function prependHashlineHeader(text: string, context: HashlineHeaderContext | undefined): string {
	return context ? `${context.header}\n${text}` : text;
}

export function formatTextWithMode(
	text: string,
	startNum: number,
	shouldAddHashLines: boolean,
	shouldAddLineNumbers: boolean,
): string {
	if (shouldAddHashLines) return formatNumberedLines(text, startNum);
	if (shouldAddLineNumbers) return prependLineNumbers(text, startNum);
	return text;
}

export const BRACKET_CONTEXT_ELLIPSIS = "…";

function formatLineEntryWithMode(entry: LineEntry, shouldAddHashLines: boolean, shouldAddLineNumbers: boolean): string {
	if (entry.kind === "ellipsis") return BRACKET_CONTEXT_ELLIPSIS;
	return formatSingleLine(entry.lineNumber, entry.text, shouldAddHashLines, shouldAddLineNumbers);
}

export function formatLineEntriesWithMode(
	entries: readonly LineEntry[],
	shouldAddHashLines: boolean,
	shouldAddLineNumbers: boolean,
): string {
	return entries.map(entry => formatLineEntryWithMode(entry, shouldAddHashLines, shouldAddLineNumbers)).join("\n");
}

/** Line count of file content: 0 for empty text, otherwise N newlines ⇒ N+1 lines. */
export function countTextLines(text: string): number {
	return text.length === 0 ? 0 : countNewlines(text) + 1;
}

/** Count addressable lines without splitting; a terminal LF closes the last line. */
function countSplitLines(text: string): number {
	if (text.length === 0) return 0;
	return countNewlines(text) + (text.endsWith("\n") ? 0 : 1);
}

/** Raw reads retain the addressable empty line of an empty source, as disk reads do. */
function countRawLines(text: string): number {
	return text.length === 0 ? 1 : countSplitLines(text);
}

/** `lines.slice(start, end).join("\n")` as a substring of the `text` that `lines` was split from. */
function sliceLineRange(text: string, lines: readonly string[], start: number, end: number): string {
	let from = 0;
	for (let i = 0; i < start; i++) from += lines[i].length + 1;
	let to = from;
	for (let i = start; i < end; i++) to += lines[i].length + 1;
	return text.slice(from, Math.max(from, to - 1));
}

/**
 * Slice a raw range without splitting the whole text, keeping its last line's terminator
 * so consecutive ranges concatenate to the source.
 */
function sliceRawLineRange(text: string, start: number, end: number): string {
	let from = 0;
	for (let i = 0; i < start; i++) from = text.indexOf("\n", from) + 1;
	let to = from;
	for (let i = start; i < end; i++) {
		const newlineAt = text.indexOf("\n", to);
		to = newlineAt === -1 ? text.length + 1 : newlineAt + 1;
	}
	return text.slice(from, to);
}

export function contiguousLineNumbers(startLine: number, count: number): number[] {
	const lines: number[] = [];
	for (let offset = 0; offset < count; offset++) lines.push(startLine + offset);
	return lines;
}

export function lineNumbersFromSpans(spans: readonly { startLine: number; endLine: number }[]): number[] {
	const lines: number[] = [];
	for (const span of spans) {
		for (let line = span.startLine; line <= span.endLine; line++) lines.push(line);
	}
	return lines;
}

function recordInMemorySeenLines(
	session: ToolSession,
	absolutePath: string | undefined,
	fullText: string,
	seenLines: readonly number[] | undefined,
	sourceStartLine?: number,
): void {
	if (!absolutePath || !path.isAbsolute(absolutePath) || !seenLines || seenLines.length === 0) return;
	if (sourceStartLine !== undefined) {
		getEditStore(session).recordSnapshotFile(
			absolutePath,
			seenLines.map(line => line + sourceStartLine - 1),
		);
	} else {
		getEditStore(session).recordSnapshot(absolutePath, normalizeToLF(fullText), [...seenLines]);
	}
}

/** `entries` renumbered by `offset` lines, mapping an excerpt's lines onto its backing file. */
function offsetLineEntries(entries: readonly LineEntry[], offset: number): readonly LineEntry[] {
	if (offset === 0) return entries;
	return entries.map(entry => (entry.kind === "line" ? { ...entry, lineNumber: entry.lineNumber + offset } : entry));
}

/**
 * How an in-memory read prefixes its rows (hashlines win over line numbers), stamped on `details`, and the hashline
 * context it records for `options.sourcePath`.
 */
function inMemoryRowFormat(
	session: ToolSession,
	text: string,
	options: Pick<InMemoryTextOptions, "sourcePath" | "hashlinePath" | "sourceStartLine">,
	displayMode: FileDisplayMode,
	details: ReadToolDetails,
): { hashLines: boolean; lineNumbers: boolean; hashContext: HashlineHeaderContext | undefined } {
	const hashLines = displayMode.hashLines;
	const lineNumbers = hashLines ? false : displayMode.lineNumbers;
	details.rowPrefixes = hashLines || lineNumbers;
	const hashContext =
		hashLines && options.sourcePath
			? recordFullHashlineContext(
					session,
					options.sourcePath,
					options.hashlinePath ?? formatPathRelativeToCwd(options.sourcePath, session.cwd),
					text,
					options.sourceStartLine,
				)
			: undefined;
	return { hashLines, lineNumbers, hashContext };
}

function lineNumbersFromEntries(entries: readonly LineEntry[]): number[] {
	const lines: number[] = [];
	for (const entry of entries) {
		if (entry.kind === "line") lines.push(entry.lineNumber);
	}
	return lines;
}

/** Sample ranges shown in the footer to demonstrate the multi-range syntax. */
const FOOTER_RANGE_SAMPLES = 2;

/**
 * Footer appended to summarized reads telling the model how to recover the
 * elided body. Without this hint, agents either ignore the `…`/`{ … }`
 * markers or burn a turn guessing the right selector (see issue #1046). The
 * footer demonstrates the multi-range selector syntax with concrete sample
 * ranges drawn from the actual elision so the model re-reads only what it
 * needs instead of falling back to `:raw` or whole-file reads.
 */
export function formatSummaryElisionFooter(
	readPath: string,
	elidedRanges: ReadonlyArray<ElidedRange>,
	elidedLines: number,
): string {
	if (elidedRanges.length === 0) return "";
	const sampleCount = Math.min(elidedRanges.length, FOOTER_RANGE_SAMPLES);
	const selector = elidedRanges
		.slice(0, sampleCount)
		.map(r => `${r.start}-${r.end}`)
		.join(",");
	const example = `${readPath}:${selector}`;
	const tail = elidedRanges.length > sampleCount ? `, e.g. ${example}` : ` with ${example}`;
	return `[…${elidedLines}ln elided; re-read needed ranges${tail}]`;
}
export const READ_CHUNK_SIZE = 8 * 1024;

/** Maximum requested lines returned inline for a single explicit-selector text read page. */
export const EXPLICIT_RANGE_MAX_LINES = 120;
/** Maximum display UTF-8 bytes returned inline for a single explicit-selector text read page. */
export const EXPLICIT_RANGE_MAX_BYTES = 6 * 1024;

export interface ExplicitRangePaginationNoticeOptions {
	/** Model-facing path (exact, cwd-relative or absolute) for the `next: read ...` hint. */
	readPath: string;
	/** Requested line spans shown on this page (1-indexed inclusive). */
	shownSpans: readonly { startLine: number; endLine: number }[];
	/** Total in-bounds selected lines in the request, when known. */
	totalSelectedLines?: number;
	/** Total selected range description (e.g. "1-480", "101-480", "1-150,300-480", "100-"). */
	selectedRangeLabel: string;
	/** Exact selector for the remaining pages (e.g. "121-480", "raw:121-480", "121-150,300-480"). */
	nextSelector: string;
	/** Limit that triggered pagination on this page. */
	truncatedBy: "lines" | "bytes";
	/** Byte limit shown when `truncatedBy === "bytes"`. */
	maxBytes?: number;
	/** Session artifact id (`local://<id>.log`) holding the complete selected output, if saved. */
	artifactId?: string;
}

/** Format a deterministic inline pagination footer for oversized explicit-selector reads. */
export function formatExplicitRangePaginationNotice(options: ExplicitRangePaginationNoticeOptions): string {
	const shownLabel = options.shownSpans.map(span => `${span.startLine}-${span.endLine}`).join(",");
	const isSimpleFromStart =
		options.shownSpans.length === 1 &&
		options.shownSpans[0].startLine === 1 &&
		options.totalSelectedLines !== undefined &&
		options.selectedRangeLabel === `1-${options.totalSelectedLines}`;
	const byteLimitSuffix =
		options.truncatedBy === "bytes"
			? `${formatBytes(options.maxBytes ?? EXPLICIT_RANGE_MAX_BYTES)} limit`
			: undefined;

	let base: string;
	if (isSimpleFromStart) {
		base = `Showing lines ${shownLabel} of ${options.totalSelectedLines}`;
		if (byteLimitSuffix) base += ` (${byteLimitSuffix})`;
	} else if (options.totalSelectedLines !== undefined) {
		const meta = byteLimitSuffix ? `${options.selectedRangeLabel}, ${byteLimitSuffix}` : options.selectedRangeLabel;
		base = `Showing lines ${shownLabel} of ${options.totalSelectedLines} selected (${meta})`;
	} else {
		const meta = byteLimitSuffix
			? `selected ${options.selectedRangeLabel}, ${byteLimitSuffix}`
			: `selected ${options.selectedRangeLabel}`;
		base = `Showing lines ${shownLabel} (${meta})`;
	}

	const clauses = [base, `next: read ${options.readPath}:${options.nextSelector}`];
	if (options.artifactId !== undefined) {
		clauses.push(formatFullOutputReference(options.artifactId));
	}
	return `[${clauses.join("; ")}]`;
}

/** Format a non-empty list of 1-indexed inclusive ranges into a read selector (with optional `raw:` prefix). */
export function formatLineRangeSelector(ranges: readonly LineRange[], raw: boolean): string {
	const joined = ranges
		.map(range => (range.endLine !== undefined ? `${range.startLine}-${range.endLine}` : `${range.startLine}-`))
		.join(",");
	return raw ? `raw:${joined}` : joined;
}

/** Whether the session or tool context can persist an output artifact for oversized ranged reads. */
export function canPersistSelectedRangeArtifact(session: ToolSession, toolContext?: AgentToolContext): boolean {
	return Boolean(session.allocateOutputArtifact || toolContext?.sessionManager?.saveArtifact);
}

/** Persist the complete selected output through the session artifact mechanism (`local://<id>.log`). */
export async function persistSelectedRangeArtifact(
	session: ToolSession,
	text: string,
	toolContext?: AgentToolContext,
): Promise<string | undefined> {
	const fromSession = await saveOutputArtifact(session, text);
	if (fromSession) return fromSession;
	try {
		return await toolContext?.sessionManager?.saveArtifact(text);
	} catch {
		return undefined;
	}
}

/**
 * Context lines added around an explicit range read. Anchor-stale failures
 * cluster on edits whose anchors land just outside the most recent read
 * window, but the data (`scripts/session-stats/analyze_selector_reads.py`)
 * shows most follow-up reads are disjoint hops, not adjacent extensions —
 * so symmetric padding rarely pays for itself.
 *
 * Leading=1 catches accidental single-line reads where the anchor is the
 * line immediately above the requested start. Trailing=3 buffers the
 * common case where the agent asks for a narrow range and then needs the
 * next few lines to disambiguate an anchor.
 */
export const RANGE_LEADING_CONTEXT_LINES = 1;
export const RANGE_TRAILING_CONTEXT_LINES = 3;

/**
 * Expand a [start, end) range with leading/trailing context lines on the
 * sides where the user actually constrained the range. A start of 0 (no
 * explicit offset) does not get leading context — that's already an
 * open-ended read from the top.
 */
function expandRangeWithContext(
	requestedStart: number,
	requestedEnd: number,
	totalLines: number,
	expandStart: boolean,
	expandEnd: boolean,
): { startLine: number; endLine: number } {
	return {
		startLine: expandStart ? Math.max(0, requestedStart - RANGE_LEADING_CONTEXT_LINES) : requestedStart,
		endLine: expandEnd ? Math.min(totalLines, requestedEnd + RANGE_TRAILING_CONTEXT_LINES) : requestedEnd,
	};
}

/** Options shared by the in-memory text builders; `raw` flips the line split to verbatim `\n` segments. */
export interface InMemoryTextOptions {
	details?: ReadToolDetails;
	sourcePath?: string;
	/** Path the `[PATH#TAG]` header names when it is not `sourcePath` (a remote URL read through a local mirror). */
	hashlinePath?: string;
	/** Excerpt provenance: input line 1 maps to this backing-file line. */
	sourceStartLine?: number;
	sourceUrl?: string;
	sourceInternal?: string;
	entityLabel: string;
	ignoreResultLimits?: boolean;
	programmatic?: boolean;
	raw?: boolean;
	immutable?: boolean;
	/** Model-facing path for explicit-range pagination hints (`next: read <path>:<range>`); omitted disables explicit-range pagination. */
	explicitRangePath?: string;
	/** Tool execution context for fallback artifact persistence. */
	toolContext?: AgentToolContext;
}

/**
 * Render any read selector against in-memory text. Pins `:-N` tails to the
 * text's addressable line count, then dispatches multi-range selectors to
 * {@link buildInMemoryMultiRangeResult} and everything else to
 * {@link buildInMemoryTextResult}. Raw mode is derived from the selector.
 */
export async function buildInMemorySelectorResult(
	session: ToolSession,
	text: string,
	parsed: ParsedSelector,
	options: Omit<InMemoryTextOptions, "raw">,
): Promise<AgentToolResult<ReadToolDetails>> {
	const raw = isRawSelector(parsed);
	const totalLines = raw ? countRawLines(text) : countSplitLines(text);
	const sel = resolveTailSelector(parsed, totalLines);
	if (sel.kind === "lines" && sel.ranges.length > 1) {
		return buildInMemoryMultiRangeResult(session, text, sel.ranges, { ...options, raw });
	}
	const { offset, limit } = selToOffsetLimit(sel);
	return buildInMemoryTextResult(session, text, offset, limit, { ...options, raw });
}

export async function buildInMemoryTextResult(
	session: ToolSession,
	text: string,
	offset: number | undefined,
	limit: number | undefined,
	options: InMemoryTextOptions,
): Promise<AgentToolResult<ReadToolDetails>> {
	const displayMode = resolveFileDisplayMode(session, { raw: options.raw, immutable: options.immutable });
	const details = options.details ?? {};
	const rawDisplay = options.raw === true;
	if (rawDisplay) details.raw = true;
	// Raw mode addresses verbatim `\n` segments and shows no block context, so it
	// slices the window straight out of `text`; only addressable reads need every line.
	const allLines = rawDisplay ? undefined : splitAddressableFileLines(text);
	const totalLines = allLines ? allLines.length : countRawLines(text);
	details.totalLines = totalLines;
	// User-requested 0-indexed range start. Lines BEFORE this are leading
	// context (added below if offset is explicit).
	const requestedStart = offset ? Math.max(0, offset - 1) : 0;
	const ignoreResultLimits = options.ignoreResultLimits ?? false;
	const requestedEnd = limit !== undefined ? Math.min(requestedStart + limit, totalLines) : totalLines;
	// Expand only on sides the user actually constrained: leading context
	// when offset>1, trailing context when a finite limit was set. Raw mode
	// never expands — without line numbers the padding is indistinguishable
	// from requested content, so `raw:31-31` must return line 31 and nothing
	// else (verbatim-extraction contract).
	const expanded = expandRangeWithContext(
		requestedStart,
		requestedEnd,
		totalLines,
		!rawDisplay && offset !== undefined && offset > 1,
		!rawDisplay && limit !== undefined,
	);
	let startLine = expanded.startLine;
	const endLine = expanded.endLine;
	// Reserve row prefixes as the filesystem reader does, capped at half the spill threshold.
	const spillThreshold = resolveArtifactSpillThreshold(session.settings);
	const pageLines = Math.min(endLine - startLine, DEFAULT_MAX_LINES);
	const prefixWidth = displayMode.lineNumbers ? String(startLine + pageLines).length + 1 : 0;
	const maxBytes = Math.min(
		DEFAULT_MAX_BYTES,
		spillThreshold - Math.min(pageLines * prefixWidth, Math.floor(spillThreshold / 2)),
	);

	const resultBuilder = toolResult(details);
	if (options.sourcePath) {
		resultBuilder.sourcePath(options.sourcePath);
	}
	if (options.sourceUrl) {
		resultBuilder.sourceUrl(options.sourceUrl);
	}
	if (options.sourceInternal) {
		resultBuilder.sourceInternal(options.sourceInternal);
	}

	if (requestedStart >= totalLines) {
		const suggestion =
			totalLines === 0
				? `The ${options.entityLabel} is empty.`
				: `Use :1- to read from the start, or :${totalLines} to read the last line.`;
		const notice = `Line ${requestedStart + 1} is beyond end of ${options.entityLabel} (${totalLines} lines total). ${suggestion}`;
		return resultBuilder
			.text(appendReadBoundsNotice("", notice, details, text.length > 0, options.programmatic))
			.done();
	}

	// Measure the range as a substring of `text` (equal to joining it) so a large range isn't
	// copied only for `truncateHead` to keep its head. Branches that emit the whole range
	// re-join it so the result never pins `text` through a substring.
	const explicitRangePath =
		!ignoreResultLimits && !options.programmatic && (offset !== undefined || limit !== undefined)
			? options.explicitRangePath
			: undefined;
	const selectedLineCount = requestedEnd - requestedStart;
	const explicitPageMaxBytes = Math.min(EXPLICIT_RANGE_MAX_BYTES, maxBytes);
	let explicitPaginated = false;
	let explicitTruncatedBy: "lines" | "bytes" = "lines";
	let explicitPageEnd = endLine;
	let explicitPageBytes = 0;
	let explicitSelectedBytes = 0;
	let explicitFirstLineExceedsHardCap = false;

	if (explicitRangePath !== undefined && selectedLineCount > 1) {
		const requestedSlice = allLines
			? sliceLineRange(text, allLines, requestedStart, requestedEnd)
			: sliceRawLineRange(text, requestedStart, requestedEnd);
		const rawSliceBody = !allLines && requestedSlice.endsWith("\n") ? requestedSlice.slice(0, -1) : requestedSlice;
		explicitSelectedBytes = Buffer.byteLength(rawSliceBody, "utf-8");
		if (selectedLineCount > EXPLICIT_RANGE_MAX_LINES || explicitSelectedBytes > EXPLICIT_RANGE_MAX_BYTES) {
			explicitPaginated = true;
			const rawSegments = allLines ? undefined : rawSliceBody.split("\n");
			const getLine = (index: number): string =>
				allLines ? (allLines[index] ?? "") : (rawSegments![index - requestedStart] ?? "");
			const collectExplicitPage = (
				from: number,
				leading: number,
				allowFirstOverSoftCap: boolean,
			): { count: number; bytes: number; stoppedBy: "lines" | "bytes"; exceedsHardCap: boolean } => {
				const maxCount = Math.min(leading + EXPLICIT_RANGE_MAX_LINES, requestedEnd - from);
				let count = 0;
				let bytes = 0;
				for (let i = 0; i < maxCount; i++) {
					const lineBytes = Buffer.byteLength(getLine(from + i), "utf-8");
					const sep = count > 0 ? 1 : 0;
					if (count === 0) {
						if (lineBytes > maxBytes) {
							return { count: 0, bytes: 0, stoppedBy: "bytes", exceedsHardCap: true };
						}
						if (lineBytes > explicitPageMaxBytes) {
							if (!allowFirstOverSoftCap) {
								return { count: 0, bytes: 0, stoppedBy: "bytes", exceedsHardCap: false };
							}
							return { count: 1, bytes: lineBytes, stoppedBy: "bytes", exceedsHardCap: false };
						}
						count = 1;
						bytes = lineBytes;
						continue;
					}
					if (bytes + sep + lineBytes > explicitPageMaxBytes) {
						return { count, bytes, stoppedBy: "bytes", exceedsHardCap: false };
					}
					count++;
					bytes += sep + lineBytes;
				}
				return { count, bytes, stoppedBy: "lines", exceedsHardCap: false };
			};

			let leading = startLine < requestedStart ? requestedStart - startLine : 0;
			let attempt = collectExplicitPage(startLine, leading, leading === 0);
			if (leading > 0 && attempt.count <= leading) {
				startLine = requestedStart;
				leading = 0;
				attempt = collectExplicitPage(startLine, 0, true);
			}
			if (attempt.exceedsHardCap) {
				explicitPaginated = false;
				explicitFirstLineExceedsHardCap = true;
			} else {
				explicitPageEnd = startLine + attempt.count;
				explicitPageBytes = attempt.bytes;
				explicitTruncatedBy = attempt.stoppedBy;
			}
		}
	}

	let selectedRange = allLines
		? sliceLineRange(text, allLines, startLine, explicitPaginated ? explicitPageEnd : endLine)
		: sliceRawLineRange(text, startLine, explicitPaginated ? explicitPageEnd : endLine);
	let truncation =
		ignoreResultLimits || explicitPaginated
			? noTruncResult(selectedRange)
			: truncateHead(selectedRange, { maxBytes });
	if (explicitFirstLineExceedsHardCap) {
		truncation = truncateHead(selectedRange, { maxBytes });
	}
	// The leading context line must not cost the requested start line: when the byte budget
	// stops at or inside it, `:<start>` would widen to the same context and repeat this page.
	// The whole text is in memory, so drop the context and page from the requested line.
	if (
		!explicitPaginated &&
		allLines &&
		startLine < requestedStart &&
		(truncation.firstLineExceedsLimit ||
			(truncation.truncated && (truncation.outputLines ?? 0) <= requestedStart - startLine))
	) {
		startLine = requestedStart;
		selectedRange = sliceLineRange(text, allLines, startLine, endLine);
		truncation = truncateHead(selectedRange, { maxBytes });
	}
	const startLineDisplay = startLine + 1;
	const effectiveEndLine = explicitPaginated ? explicitPageEnd : endLine;
	const joinSelectedLines = (): string =>
		(allLines ? allLines.slice(startLine, effectiveEndLine) : selectedRange.split("\n")).join("\n");
	const userLimitedLines = limit !== undefined ? endLine - startLine : undefined;
	// Any numbered display short of the whole text shows block context around it; plain rows could not tell
	// an off-window block boundary from the selection.
	if (
		displayMode.lineNumbers &&
		options.sourcePath &&
		options.sourceStartLine === undefined &&
		!truncation.firstLineExceedsLimit &&
		(startLine > 0 || effectiveEndLine < totalLines || truncation.truncated || explicitPaginated)
	) {
		await warmBlockContext({ path: options.sourcePath, text });
	}

	const {
		hashLines: shouldAddHashLines,
		lineNumbers: shouldAddLineNumbers,
		hashContext,
	} = inMemoryRowFormat(session, text, options, displayMode, details);
	let emittedHashlineHeader = false;
	let seenLines: number[] | undefined;
	let rawSeenLines: number[] | undefined;
	// Callers pass the displayed line count: raw content keeps its last line's terminator,
	// so the count cannot be derived from the text.
	const formatText = (content: string, startNum: number, lineCount: number): string => {
		startNum += (options.sourceStartLine ?? 1) - 1;
		details.displayContent = {
			text: content,
			startLine: startNum,
			lineNumbers: Array.from({ length: lineCount }, (_, i) => startNum + i),
		};
		if (shouldAddHashLines) seenLines = contiguousLineNumbers(startNum, lineCount);
		const formatted = formatTextWithMode(content, startNum, shouldAddHashLines, shouldAddLineNumbers);
		if (!hashContext || emittedHashlineHeader) return formatted;
		emittedHashlineHeader = true;
		return prependHashlineHeader(formatted, hashContext);
	};
	const formatLineEntries = (entries: readonly LineEntry[], startNum: number): string => {
		const sourceOffset = (options.sourceStartLine ?? 1) - 1;
		entries = offsetLineEntries(entries, sourceOffset);
		startNum += sourceOffset;
		const firstLine = entries.find(entry => entry.kind === "line");
		details.displayContent = {
			text: lineEntriesToPlainText(entries, BRACKET_CONTEXT_ELLIPSIS),
			startLine: firstLine?.kind === "line" ? firstLine.lineNumber : startNum,
			lineNumbers: entries.map(entry => (entry.kind === "line" ? entry.lineNumber : null)),
		};
		if (shouldAddHashLines) seenLines = lineNumbersFromEntries(entries);
		const formatted = formatLineEntriesWithMode(entries, shouldAddHashLines, shouldAddLineNumbers);
		if (!hashContext || emittedHashlineHeader) return formatted;
		emittedHashlineHeader = true;
		return prependHashlineHeader(formatted, hashContext);
	};
	const buildLineEntries = (lines: readonly string[], endLineDisplay: number): LineEntry[] =>
		buildLineEntriesWithBlockContext(
			lines,
			[{ startLine: startLineDisplay, endLine: endLineDisplay }],
			{ path: options.sourceStartLine === undefined ? options.sourcePath : undefined, text },
			{ blockContext: displayMode.lineNumbers },
		);

	let outputText: string;
	let truncationInfo: { result: TruncationResult; options: TruncationMetaInput } | undefined;

	if (explicitPaginated && explicitRangePath !== undefined) {
		const pageLineCount = effectiveEndLine - startLine;
		if (!allLines) {
			rawSeenLines = contiguousLineNumbers(startLineDisplay, pageLineCount);
			outputText = formatText(joinSelectedLines(), startLineDisplay, pageLineCount);
		} else {
			outputText = formatLineEntries(buildLineEntries(allLines, effectiveEndLine), startLineDisplay);
		}
		let artifactId: string | undefined;
		if (canPersistSelectedRangeArtifact(session, options.toolContext)) {
			const fullSelected = !allLines
				? sliceRawLineRange(text, requestedStart, requestedEnd)
				: (() => {
						const artifactBody = formatTextWithMode(
							allLines.slice(expanded.startLine, expanded.endLine).join("\n"),
							expanded.startLine + 1 + ((options.sourceStartLine ?? 1) - 1),
							shouldAddHashLines,
							shouldAddLineNumbers,
						);
						return prependHashlineHeader(artifactBody, hashContext);
					})();
			artifactId = await persistSelectedRangeArtifact(session, fullSelected, options.toolContext);
		}
		const shownRequestedStart = requestedStart + 1;
		const shownRequestedEnd = effectiveEndLine;
		const nextStart = shownRequestedEnd + 1;
		const nextRange = `${nextStart}-${requestedEnd}`;
		const nextSelector = rawDisplay ? `raw:${nextRange}` : nextRange;
		const paginationNotice = formatExplicitRangePaginationNotice({
			readPath: explicitRangePath,
			shownSpans: [{ startLine: shownRequestedStart, endLine: shownRequestedEnd }],
			totalSelectedLines: selectedLineCount,
			selectedRangeLabel: `${shownRequestedStart}-${requestedEnd}`,
			nextSelector,
			truncatedBy: explicitTruncatedBy,
			maxBytes: explicitPageMaxBytes,
			artifactId,
		});
		outputText += `\n\n${paginationNotice}`;
		const pageTruncation: TruncationResult = {
			content: selectedRange,
			truncated: true,
			truncatedBy: explicitTruncatedBy,
			totalLines: selectedLineCount,
			totalBytes: explicitSelectedBytes,
			outputLines: pageLineCount,
			outputBytes: explicitPageBytes,
			lastLinePartial: false,
			firstLineExceedsLimit: false,
		};
		details.truncation = toReadTruncationStats(pageTruncation);
		truncationInfo = {
			result: pageTruncation,
			options: {
				direction: "head",
				startLine: startLineDisplay,
				totalFileLines: totalLines,
				nextOffset: nextStart,
				maxBytes: explicitTruncatedBy === "bytes" ? explicitPageMaxBytes : undefined,
				artifactId,
				noticeInlined: true,
			},
		};
	} else if (truncation.firstLineExceedsLimit) {
		const firstLine = allLines ? (allLines[startLine] ?? "") : selectedRange.split("\n", 1)[0];
		const firstLineBytes = Buffer.byteLength(firstLine, "utf-8");
		const snippet = truncateHeadBytes(firstLine, maxBytes);

		if (shouldAddHashLines) {
			outputText = `[Line ${startLineDisplay} is ${formatBytes(
				firstLineBytes,
			)}, exceeds ${formatBytes(maxBytes)} limit. Hashline output requires full lines; cannot emit an editable numbered preview for a truncated line.]`;
		} else {
			outputText = formatText(snippet.text, startLineDisplay, countTextLines(snippet.text));
		}

		if (snippet.text.length === 0) {
			outputText = `[Line ${startLineDisplay} is ${formatBytes(
				firstLineBytes,
			)}, exceeds ${formatBytes(maxBytes)} limit. Unable to display a valid UTF-8 snippet.]`;
		}

		details.truncation = toReadTruncationStats(truncation);
		truncationInfo = {
			result: truncation,
			options: { direction: "head", startLine: startLineDisplay, totalFileLines: totalLines },
		};
	} else if (truncation.truncated) {
		const outputLines = truncation.outputLines ?? countTextLines(truncation.content);
		const endLineDisplay = startLineDisplay + Math.max(0, outputLines - 1);
		if (!allLines) {
			rawSeenLines = contiguousLineNumbers(startLineDisplay, outputLines);
			outputText = formatText(truncation.content, startLineDisplay, outputLines);
		} else {
			outputText = formatLineEntries(buildLineEntries(allLines, endLineDisplay), startLineDisplay);
		}
		details.truncation = toReadTruncationStats(truncation);
		truncationInfo = {
			result: truncation,
			// Without `maxBytes` the notice reports the bytes shown as the limit.
			options: {
				direction: "head",
				startLine: startLineDisplay,
				totalFileLines: totalLines,
				maxBytes,
			},
		};
	} else if (!rawDisplay && userLimitedLines !== undefined && startLine + userLimitedLines < totalLines) {
		const remaining = totalLines - (startLine + userLimitedLines);
		const nextOffset = startLine + userLimitedLines + 1;

		if (!allLines) {
			rawSeenLines = contiguousLineNumbers(startLineDisplay, userLimitedLines);
			outputText = formatText(joinSelectedLines(), startLineDisplay, userLimitedLines);
		} else {
			outputText = formatLineEntries(buildLineEntries(allLines, endLine), startLineDisplay);
		}
		outputText += `\n\n[${remaining} more lines in ${options.entityLabel}. Use :${nextOffset}- to continue]`;
	} else {
		if (!allLines) {
			rawSeenLines = contiguousLineNumbers(startLineDisplay, endLine - startLine);
			outputText = formatText(joinSelectedLines(), startLineDisplay, endLine - startLine);
		} else {
			outputText = formatLineEntries(buildLineEntries(allLines, endLine), startLineDisplay);
		}
	}

	if (hashContext?.tag && options.sourcePath && seenLines) {
		getEditStore(session).recordSeenLines(options.sourcePath, hashContext.tag, seenLines);
	}
	if (options.raw === true && options.sourcePath && options.immutable !== true && rawSeenLines) {
		recordInMemorySeenLines(session, options.sourcePath, text, rawSeenLines, options.sourceStartLine);
	}
	resultBuilder.text(outputText);
	// Like filesystem pages, converted documents and URL text can be re-read by source
	// line. Preserve that continuation rather than spilling an already bounded page.
	if (
		!ignoreResultLimits &&
		!truncation.firstLineExceedsLimit &&
		(explicitPaginated || Buffer.byteLength(outputText, "utf-8") <= resolveInlineByteCapBudget(session.settings))
	) {
		resultBuilder.pagedSource();
	}
	if (truncationInfo) {
		resultBuilder.truncation(truncationInfo.result, truncationInfo.options);
	}
	return resultBuilder.done();
}

/**
 * Render a multi-range read against in-memory text. Each range emits a
 * formatted block with its own anchors / line numbers, blocks are joined
 * with an elision separator, and ranges past EOF surface as `[…]` notices
 * so the model can correct the next call. No leading/trailing context is
 * added — multi-range callers always specify exact bounds.
 */
export async function buildInMemoryMultiRangeResult(
	session: ToolSession,
	text: string,
	ranges: readonly LineRange[],
	options: Omit<InMemoryTextOptions, "ignoreResultLimits">,
): Promise<AgentToolResult<ReadToolDetails>> {
	const displayMode = resolveFileDisplayMode(session, { raw: options.raw, immutable: options.immutable });
	const details = options.details ?? {};
	if (options.raw) details.raw = true;
	// Raw mode only emits the requested windows, so it never splits the whole text.
	const allLines = options.raw === true ? undefined : splitAddressableFileLines(text);
	const totalLines = allLines ? allLines.length : countRawLines(text);
	details.totalLines = totalLines;
	const {
		hashLines: shouldAddHashLines,
		lineNumbers: shouldAddLineNumbers,
		hashContext,
	} = inMemoryRowFormat(session, text, options, displayMode, details);
	let emittedHashlineHeader = false;

	let seenLines: number[] | undefined;
	const resultBuilder = toolResult(details);
	if (options.sourcePath) resultBuilder.sourcePath(options.sourcePath);
	if (options.sourceUrl) resultBuilder.sourceUrl(options.sourceUrl);
	if (options.sourceInternal) resultBuilder.sourceInternal(options.sourceInternal);

	const outOfBounds: LineRange[] = [];
	const visibleSpans: Array<{ startLine: number; endLine: number }> = [];
	const rawParts: string[] = [];
	for (const range of ranges) {
		if (range.startLine > totalLines) {
			outOfBounds.push(range);
			continue;
		}
		const effectiveEnd = Math.min(range.endLine ?? totalLines, totalLines);
		visibleSpans.push({ startLine: range.startLine, endLine: effectiveEnd });
		if (!allLines) {
			// Re-join (as the split path did) so the part never pins `text` through a substring.
			rawParts.push(
				sliceRawLineRange(text, range.startLine - 1, effectiveEnd)
					.split("\n")
					.join("\n"),
			);
		}
	}

	const explicitRangePath = !options.programmatic ? options.explicitRangePath : undefined;
	let renderedSpans = visibleSpans;
	let renderedRawParts = rawParts;
	let explicitPaginated = false;
	let explicitRemainingRanges: LineRange[] = [];
	let explicitTruncatedBy: "lines" | "bytes" = "lines";
	let explicitPageLines = 0;
	let explicitPageBytes = 0;
	let explicitTotalSelectedLines = 0;
	let explicitTotalSelectedBytes = 0;
	const spillThreshold = resolveArtifactSpillThreshold(session.settings);
	const pageMaxBytes = Math.min(EXPLICIT_RANGE_MAX_BYTES, DEFAULT_MAX_BYTES, spillThreshold);

	if (explicitRangePath !== undefined && visibleSpans.length > 0) {
		const spanLines = (span: { startLine: number; endLine: number }, index: number): string[] => {
			if (allLines) return allLines.slice(span.startLine - 1, span.endLine);
			const part = rawParts[index] ?? "";
			return (part.endsWith("\n") ? part.slice(0, -1) : part).split("\n");
		};
		for (let i = 0; i < visibleSpans.length; i++) {
			const lines = spanLines(visibleSpans[i], i);
			for (const line of lines) {
				explicitTotalSelectedBytes += (explicitTotalSelectedLines > 0 ? 1 : 0) + Buffer.byteLength(line, "utf-8");
				explicitTotalSelectedLines++;
			}
		}
		if (
			explicitTotalSelectedLines > 1 &&
			(explicitTotalSelectedLines > EXPLICIT_RANGE_MAX_LINES || explicitTotalSelectedBytes > pageMaxBytes)
		) {
			explicitPaginated = true;
			const pageSpans: Array<{ startLine: number; endLine: number }> = [];
			const pageRawParts: string[] = [];
			for (let i = 0; i < visibleSpans.length; i++) {
				const span = visibleSpans[i];
				const lines = spanLines(span, i);
				let taken = 0;
				let stoppedBy: "lines" | "bytes" | undefined;
				for (let j = 0; j < lines.length; j++) {
					if (explicitPageLines >= EXPLICIT_RANGE_MAX_LINES) {
						stoppedBy = "lines";
						break;
					}
					const lineBytes = Buffer.byteLength(lines[j] ?? "", "utf-8");
					const sep = explicitPageLines > 0 ? 1 : 0;
					if (explicitPageLines > 0 && explicitPageBytes + sep + lineBytes > pageMaxBytes) {
						stoppedBy = "bytes";
						break;
					}
					taken++;
					explicitPageLines++;
					explicitPageBytes += sep + lineBytes;
					if (explicitPageLines === 1 && lineBytes > pageMaxBytes) {
						stoppedBy = "bytes";
						break;
					}
				}
				if (taken > 0) {
					const endLine = span.startLine + taken - 1;
					pageSpans.push({ startLine: span.startLine, endLine });
					if (!allLines) {
						pageRawParts.push(
							sliceRawLineRange(text, span.startLine - 1, endLine)
								.split("\n")
								.join("\n"),
						);
					}
				}
				if (taken < lines.length) {
					explicitTruncatedBy = stoppedBy ?? "lines";
					explicitRemainingRanges = [
						{ startLine: span.startLine + taken, endLine: span.endLine },
						...visibleSpans.slice(i + 1),
					];
					break;
				}
			}
			if (explicitRemainingRanges.length > 0) {
				renderedSpans = pageSpans;
				renderedRawParts = pageRawParts;
			} else {
				explicitPaginated = false;
			}
		}
	}

	let outputText = "";
	if (!allLines) {
		// Each part carries its own terminator, so the parts concatenate to the selected bytes.
		outputText = renderedRawParts.join("");
	} else if (renderedSpans.length > 0) {
		if (
			displayMode.lineNumbers &&
			options.sourcePath &&
			options.sourceStartLine === undefined &&
			!spansCoverEveryLine(renderedSpans, totalLines)
		) {
			await warmBlockContext({ path: options.sourcePath, text });
		}
		const entries = offsetLineEntries(
			buildLineEntriesWithBlockContext(
				allLines,
				renderedSpans,
				{ path: options.sourceStartLine === undefined ? options.sourcePath : undefined, text },
				{ blockContext: displayMode.lineNumbers },
			),
			(options.sourceStartLine ?? 1) - 1,
		);
		if (shouldAddHashLines) seenLines = lineNumbersFromEntries(entries);
		const firstLine = entries.find(entry => entry.kind === "line");
		if (firstLine?.kind === "line") {
			details.displayContent = {
				text: lineEntriesToPlainText(entries, BRACKET_CONTEXT_ELLIPSIS),
				startLine: firstLine.lineNumber,
				lineNumbers: entries.map(entry => (entry.kind === "line" ? entry.lineNumber : null)),
			};
		}
		const formatted = formatLineEntriesWithMode(entries, shouldAddHashLines, shouldAddLineNumbers);
		outputText = hashContext && !emittedHashlineHeader ? prependHashlineHeader(formatted, hashContext) : formatted;
		if (hashContext) emittedHashlineHeader = true;
	}
	const notices: string[] = [];
	for (const range of outOfBounds) {
		const bound = range.endLine !== undefined ? `${range.startLine}-${range.endLine}` : `${range.startLine}-`;
		notices.push(`[Range ${bound} is beyond end of ${options.entityLabel} (${totalLines} lines total); skipped]`);
	}
	if (notices.length > 0) {
		const notice = notices.join("\n");
		const allRangesSkipped = outOfBounds.length === ranges.length;
		outputText = appendReadBoundsNotice(
			outputText,
			notice,
			details,
			allRangesSkipped && text.length > 0,
			options.programmatic,
		);
	}
	if (explicitPaginated && explicitRangePath !== undefined && explicitRemainingRanges.length > 0) {
		let artifactId: string | undefined;
		if (canPersistSelectedRangeArtifact(session, options.toolContext)) {
			const fullSelected = !allLines
				? rawParts.join("")
				: (() => {
						const fullEntries = offsetLineEntries(
							buildLineEntriesWithBlockContext(
								allLines,
								visibleSpans,
								{ path: options.sourceStartLine === undefined ? options.sourcePath : undefined, text },
								{ blockContext: displayMode.lineNumbers },
							),
							(options.sourceStartLine ?? 1) - 1,
						);
						const formatted = formatLineEntriesWithMode(fullEntries, shouldAddHashLines, shouldAddLineNumbers);
						return prependHashlineHeader(formatted, hashContext);
					})();
			artifactId = await persistSelectedRangeArtifact(session, fullSelected, options.toolContext);
		}
		const paginationNotice = formatExplicitRangePaginationNotice({
			readPath: explicitRangePath,
			shownSpans: renderedSpans,
			totalSelectedLines: explicitTotalSelectedLines,
			selectedRangeLabel: formatLineRangeSelector(visibleSpans, false),
			nextSelector: formatLineRangeSelector(explicitRemainingRanges, options.raw === true),
			truncatedBy: explicitTruncatedBy,
			maxBytes: pageMaxBytes,
			artifactId,
		});
		outputText = outputText ? `${outputText}\n\n${paginationNotice}` : paginationNotice;
		const pageTruncation: TruncationResult = {
			content: outputText,
			truncated: true,
			truncatedBy: explicitTruncatedBy,
			totalLines: explicitTotalSelectedLines,
			totalBytes: explicitTotalSelectedBytes,
			outputLines: explicitPageLines,
			outputBytes: explicitPageBytes,
			lastLinePartial: false,
			firstLineExceedsLimit: false,
		};
		details.truncation = toReadTruncationStats(pageTruncation);
		resultBuilder.pagedSource();
		resultBuilder.truncation(pageTruncation, {
			direction: "head",
			startLine: renderedSpans[0]?.startLine ?? 1,
			totalFileLines: totalLines,
			nextOffset: explicitRemainingRanges[0]?.startLine,
			maxBytes: explicitTruncatedBy === "bytes" ? pageMaxBytes : undefined,
			artifactId,
			noticeInlined: true,
		});
	}
	if (hashContext?.tag && options.sourcePath && seenLines) {
		getEditStore(session).recordSeenLines(options.sourcePath, hashContext.tag, seenLines);
	}
	if (options.raw === true && options.sourcePath && options.immutable !== true && renderedSpans.length > 0) {
		recordInMemorySeenLines(
			session,
			options.sourcePath,
			text,
			lineNumbersFromSpans(renderedSpans),
			options.sourceStartLine,
		);
	}
	resultBuilder.text(outputText);
	return resultBuilder.done();
}
export function decodeUtf8Text(bytes: Uint8Array): string | null {
	if (bytes.indexOf(0) !== -1) return null;

	try {
		return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
	} catch {
		return null;
	}
}

export function prependSuffixResolutionNotice(
	text: string,
	suffixResolution?: ReadToolDetails["suffixResolution"],
): string {
	if (!suffixResolution || suffixResolution.raw) return text;

	const notice = `[Path '${suffixResolution.from}' not found; resolved to '${suffixResolution.to}' via suffix match]`;
	return text ? `${notice}\n${text}` : notice;
}
/**
 * Tag Markdown reads for the TUI's formatted preview, gated on the opt-in
 * `read.renderMarkdown` setting. Off by default; when disabled, no local
 * read is tagged `text/markdown`, so the renderer output is identical to
 * the pre-setting behavior. Internal-URL reads keep their protocol-supplied
 * `contentType` and render as Markdown regardless of the setting.
 */
export function markMarkdownContentType(
	session: ToolSession,
	details: ReadToolDetails,
	filePath: string,
): ReadToolDetails {
	if (!details.contentType && cfgReadRenderMarkdown.get(session.settings) && isMarkdownPath(filePath)) {
		details.contentType = "text/markdown";
	}
	return details;
}
