import * as fs from "fs";
import * as path from "path";
import { formatHttpError, isRedirectFetchError, maskSecret, normalizeBaseUrl } from "./util";
import { getActiveOrgScope, orgScopeHeaders, type OrgScope } from "./org-scope";

const MAX_UPLOAD_SIZE = 500 * 1024 * 1024; // 500 MB
const MAX_DOWNLOAD_SIZE = 500 * 1024 * 1024; // 500 MB

function isWithinRoot(candidate: string, root: string): boolean {
  const normRoot = path.resolve(root);
  const normCand = path.resolve(candidate);
  if (normCand === normRoot) return true;
  const prefix = normRoot.endsWith(path.sep) ? normRoot : normRoot + path.sep;
  return normCand.startsWith(prefix);
}

function lstatOrNull(p: string): fs.Stats | null {
  try {
    return fs.lstatSync(p);
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw err;
  }
}

/**
 * Resolve the list of authorized local workspace roots for MCP file operations.
 * Always includes `cwd` (resolved through realpath) plus any extra colon/semicolon-separated
 * directories explicitly configured in `PGAI_MCP_ALLOWED_DIRS`.
 */
export function resolveAuthorizedWorkspaceRoots(
  env: Record<string, string | undefined> = process.env,
  cwd: string = process.cwd()
): string[] {
  const rawRoots = [cwd];
  const extra = env.PGAI_MCP_ALLOWED_DIRS?.trim();
  if (extra) {
    for (const entry of extra.split(path.delimiter).map((s) => s.trim()).filter(Boolean)) {
      rawRoots.push(entry);
    }
  }
  const resolved: string[] = [];
  const seen = new Set<string>();
  for (const r of rawRoots) {
    try {
      const real = fs.realpathSync(path.resolve(r));
      if (!seen.has(real)) {
        seen.add(real);
        resolved.push(real);
      }
    } catch {
      // Non-existent root ignored; fail closed below if none exist.
    }
  }
  return resolved;
}

/**
 * Shared local file-path authorization check for MCP uploads and downloads.
 *
 * - Confines resolved paths strictly inside `allowedRoots` (failing closed if none).
 * - For `mode: "read"` (uploads): rejects missing files and any symlink or traversal that
 *   resolves outside `allowedRoots`.
 * - For `mode: "write"` (downloads): rejects any path outside `allowedRoots` and `lstat`s
 *   every component below the matched root to refuse symlinks (including dangling links).
 */
export function authorizeLocalFilePath(
  filePath: string,
  opts: { allowedRoots: string[]; mode: "read" | "write"; rejectSymlinks?: boolean }
): string {
  const realRoots: string[] = [];
  for (const root of opts.allowedRoots) {
    try {
      realRoots.push(fs.realpathSync(path.resolve(root)));
    } catch {
      // Ignore non-existent roots
    }
  }
  if (realRoots.length === 0) {
    throw new Error("Access denied: no authorized workspace root is available");
  }

  const absTarget = path.resolve(filePath);

  if (opts.mode === "read") {
    const lstat = lstatOrNull(absTarget);
    if (!lstat) {
      throw new Error(`File not found: ${absTarget}`);
    }
    let realTarget: string;
    try {
      realTarget = fs.realpathSync(absTarget);
    } catch {
      throw new Error(`Access denied: cannot resolve path "${filePath}"`);
    }
    const matchedRoot = realRoots.find((r) => isWithinRoot(realTarget, r));
    if (!matchedRoot) {
      throw new Error(`Access denied: path "${filePath}" resolves outside authorized workspace roots`);
    }
    if (opts.rejectSymlinks) {
      // Walk components from the lexically matching root if available, else check target itself.
      const lexicalRoot = realRoots.find((r) => isWithinRoot(absTarget, r));
      if (!lexicalRoot) {
        throw new Error(`Access denied: path "${filePath}" uses a symlink outside authorized workspace roots`);
      }
      let cur = lexicalRoot;
      const rel = path.relative(lexicalRoot, absTarget);
      if (rel) {
        for (const comp of rel.split(path.sep)) {
          cur = path.join(cur, comp);
          const st = lstatOrNull(cur);
          if (st?.isSymbolicLink()) {
            throw new Error(`Refusing symlink: ${cur}`);
          }
        }
      }
    }
    return realTarget;
  }

  // mode === "write": find deepest existing ancestor, verify it resolves inside an authorized root,
  // then lstat every existing component below that root to refuse symlinks (including dangling links).
  let ancestor = absTarget;
  const trailingParts: string[] = [];
  while (true) {
    const st = lstatOrNull(ancestor);
    if (st !== null) {
      if (st.isSymbolicLink()) {
        throw new Error(`Refusing symlink in output path: ${ancestor}`);
      }
      break;
    }
    const parent = path.dirname(ancestor);
    if (parent === ancestor) {
      throw new Error(`Access denied: output path "${filePath}" has no existing ancestor`);
    }
    trailingParts.unshift(path.basename(ancestor));
    ancestor = parent;
  }

  let realAncestor: string;
  try {
    realAncestor = fs.realpathSync(ancestor);
  } catch {
    throw new Error(`Access denied: cannot resolve parent of "${filePath}"`);
  }

  const matchedRoot = realRoots.find((r) => isWithinRoot(realAncestor, r));
  if (!matchedRoot) {
    throw new Error(`Access denied: output path "${filePath}" is outside authorized workspace roots`);
  }

  const canonical = trailingParts.length > 0 ? path.join(realAncestor, ...trailingParts) : realAncestor;
  if (!isWithinRoot(canonical, matchedRoot)) {
    throw new Error(`Access denied: output path "${filePath}" escapes authorized workspace roots`);
  }

  // Walk every existing component from matchedRoot down to canonical via lstat to reject any symlink.
  const rel = path.relative(matchedRoot, canonical);
  const parts = rel ? rel.split(path.sep) : [];
  let cur = matchedRoot;
  for (let i = 0; i < parts.length; i++) {
    cur = path.join(cur, parts[i]);
    const st = lstatOrNull(cur);
    if (!st) continue;
    if (st.isSymbolicLink()) {
      throw new Error(`Refusing symlink in output path: ${cur}`);
    }
    if (i < parts.length - 1 && !st.isDirectory()) {
      throw new Error(`Expected directory in output path: ${cur}`);
    }
    if (i === parts.length - 1 && st.isDirectory()) {
      throw new Error(`Output path is a directory: ${cur}`);
    }
  }

  return canonical;
}

const MIME_TYPES: Record<string, string> = {
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".gif": "image/gif",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".bmp": "image/bmp",
  ".ico": "image/x-icon",
  ".pdf": "application/pdf",
  ".json": "application/json",
  ".xml": "application/xml",
  ".zip": "application/zip",
  ".gz": "application/gzip",
  ".tar": "application/x-tar",
  ".csv": "text/csv",
  ".txt": "text/plain",
  ".log": "text/plain",
  ".sql": "application/sql",
  ".html": "text/html",
  ".css": "text/css",
  ".js": "application/javascript",
  ".ts": "application/typescript",
  ".md": "text/markdown",
  ".yaml": "application/x-yaml",
  ".yml": "application/x-yaml",
};

export interface UploadFileMetadata {
  originalName: string;
  size: number;
  mimeType: string;
  uploadedAt: string;
  duration: number;
}

export interface UploadResult {
  success: boolean;
  url: string;
  metadata: UploadFileMetadata;
  requestId: string;
}

export interface UploadFileParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  storageBaseUrl: string;
  filePath: string;
  /** When set (always in MCP), restricts uploads to resolved paths inside these workspace roots. */
  allowedRoots?: string[];
  debug?: boolean;
}

/**
 * Upload a file to the storage service.
 *
 * @param params.apiKey - API token for authentication
 * @param params.storageBaseUrl - Storage service base URL
 * @param params.filePath - Local file path to upload
 * @param params.allowedRoots - Optional authorized workspace roots (enforced in MCP)
 * @param params.debug - Enable debug logging
 * @returns Upload result with URL and metadata
 */
export async function uploadFile(params: UploadFileParams): Promise<UploadResult> {
  const { apiKey, orgScope, storageBaseUrl, filePath, allowedRoots, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  if (!storageBaseUrl) {
    throw new Error("storageBaseUrl is required");
  }
  if (!filePath) {
    throw new Error("filePath is required");
  }

  const resolvedPath = allowedRoots
    ? authorizeLocalFilePath(filePath, { allowedRoots, mode: "read" })
    : path.resolve(filePath);
  if (!fs.existsSync(resolvedPath)) {
    throw new Error(`File not found: ${resolvedPath}`);
  }
  const stat = fs.statSync(resolvedPath);
  if (!stat.isFile()) {
    throw new Error(`Not a file: ${resolvedPath}`);
  }
  if (stat.size > MAX_UPLOAD_SIZE) {
    throw new Error(`File too large: ${stat.size} bytes (max ${MAX_UPLOAD_SIZE})`);
  }

  const base = normalizeBaseUrl(storageBaseUrl);
  // Warn but don't reject HTTP — CLI needs to work with localhost during development.
  // Rejecting would require an --allow-insecure flag that adds friction for local setups.
  if (new URL(base).protocol === "http:") {
    console.error("Warning: storage URL uses HTTP — API key will be sent unencrypted");
  }
  const url = `${base}/upload`;

  // readFileSync is intentional: FormData/Blob API requires the full buffer anyway,
  // and the 500MB size check above prevents excessive memory use. Streaming would
  // need a custom multipart encoder (no native stream support in fetch FormData).
  const fileBuffer = fs.readFileSync(resolvedPath);
  const fileName = path.basename(resolvedPath);

  const ext = path.extname(fileName).toLowerCase();
  const mimeType = MIME_TYPES[ext] || "application/octet-stream";

  const formData = new FormData();
  formData.append("file", new Blob([fileBuffer], { type: mimeType }), fileName);

  // FormData sets its own multipart Content-Type (with boundary), so this path
  // cannot use buildAuthHeaders; merge the org selector directly. The MCP
  // surface passes orgScope explicitly; the CLI resolves it once in preAction
  // and it arrives via getActiveOrgScope().
  const headers: Record<string, string> = {
    "access-token": apiKey,
    ...orgScopeHeaders(orgScope ?? getActiveOrgScope()),
  };

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Storage base URL: ${base}`);
    console.error(`Debug: POST URL: ${url}`);
    console.error(`Debug: File: ${resolvedPath} (${stat.size} bytes, ${mimeType})`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
  }

  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers,
      body: formData,
      redirect: "error",
    });
  } catch (err) {
    if (isRedirectFetchError(err)) {
      throw new Error(`Failed to upload file: refused HTTP redirect from ${base} to protect API credentials`);
    }
    throw err;
  }

  if (response.status >= 300 && response.status < 400) {
    throw new Error(`Failed to upload file: refused HTTP ${response.status} redirect from ${base} to protect API credentials`);
  }

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  const data = await response.text();

  if (response.ok) {
    try {
      return JSON.parse(data) as UploadResult;
    } catch {
      throw new Error(`Failed to parse upload response: ${data}`);
    }
  } else {
    throw new Error(formatHttpError("Failed to upload file", response.status, data));
  }
}

export interface DownloadFileParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  storageBaseUrl: string;
  fileUrl: string;
  outputPath?: string;
  /** When set (always in MCP), restricts destination to resolved paths inside these roots and rejects symlinks. */
  allowedRoots?: string[];
  /** When true (default in MCP), refuse to overwrite existing files (uses exclusive create `wx`). */
  exclusive?: boolean;
  /** Explicit override for `exclusive` when caller intentionally permits replacing an existing file. */
  allowOverwrite?: boolean;
  debug?: boolean;
}

export interface DownloadResult {
  savedTo: string;
  size: number;
  mimeType: string | null;
}

/**
 * Download a file from the storage service.
 *
 * @param params.apiKey - API token for authentication
 * @param params.storageBaseUrl - Storage service base URL
 * @param params.fileUrl - File URL path (e.g. /files/123/xxx.png) or full URL
 * @param params.outputPath - Local path to save the file (default: derive from URL)
 * @param params.allowedRoots - Optional authorized workspace roots (enforced in MCP)
 * @param params.exclusive - Refuse overwriting existing files via `wx` unless `allowOverwrite` is true
 * @param params.allowOverwrite - Permit replacing an existing destination file
 * @param params.debug - Enable debug logging
 * @returns Download result with saved path and size
 */
export async function downloadFile(params: DownloadFileParams): Promise<DownloadResult> {
  const { apiKey, orgScope, storageBaseUrl, fileUrl, outputPath, allowedRoots, exclusive, allowOverwrite, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  if (!storageBaseUrl) {
    throw new Error("storageBaseUrl is required");
  }
  if (!fileUrl) {
    throw new Error("fileUrl is required");
  }

  const base = normalizeBaseUrl(storageBaseUrl);
  // Warn but don't reject HTTP — same rationale as uploadFile (localhost dev).
  if (new URL(base).protocol === "http:") {
    console.error("Warning: storage URL uses HTTP — API key will be sent unencrypted");
  }

  // Support both full URLs and relative paths
  let fullUrl: string;
  if (fileUrl.startsWith("http://") || fileUrl.startsWith("https://")) {
    if (!fileUrl.startsWith(base + "/")) {
      throw new Error(`URL must be under storage base URL: ${base}`);
    }
    fullUrl = fileUrl;
  } else {
    // Relative path like /files/123/xxx.png
    const relativePath = fileUrl.startsWith("/") ? fileUrl : `/${fileUrl}`;
    fullUrl = `${base}${relativePath}`;
  }

  // Derive output filename from URL if not specified
  const urlFilename = path.basename(new URL(fullUrl).pathname);
  if (!urlFilename) {
    throw new Error("Cannot derive filename from URL; please specify --output");
  }
  const rawSaveTo = outputPath ? path.resolve(outputPath) : path.resolve(urlFilename);

  // Path traversal guard for URL-derived filenames (untrusted input) when allowedRoots is not set.
  if (!outputPath && !allowedRoots) {
    const normalizedSave = path.normalize(rawSaveTo);
    const cwd = path.normalize(process.cwd());
    // Append path.sep so that cwd "/home/u/proj" doesn't allow a sibling
    // "/home/u/proj-evil/x" via plain prefix match.
    if (normalizedSave !== cwd && !normalizedSave.startsWith(cwd + path.sep)) {
      throw new Error("Derived output path escapes current directory; please specify --output");
    }
  }

  const saveTo = allowedRoots
    ? authorizeLocalFilePath(rawSaveTo, { allowedRoots, mode: "write", rejectSymlinks: true })
    : rawSaveTo;

  const useExclusive = Boolean(exclusive) && !allowOverwrite;
  if (useExclusive && lstatOrNull(saveTo) !== null) {
    throw new Error(`File already exists: ${saveTo} (pass overwrite: true to replace it)`);
  }

  const headers: Record<string, string> = {
    "access-token": apiKey,
    ...orgScopeHeaders(orgScope ?? getActiveOrgScope()),
  };

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Storage base URL: ${base}`);
    console.error(`Debug: GET URL: ${fullUrl}`);
    console.error(`Debug: Output: ${saveTo}`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
  }

  let response: Response;
  try {
    response = await fetch(fullUrl, {
      method: "GET",
      headers,
      redirect: "error",
    });
  } catch (err) {
    if (isRedirectFetchError(err)) {
      throw new Error(`Failed to download file: refused HTTP redirect from ${base} to protect API credentials`);
    }
    throw err;
  }

  if (response.status >= 300 && response.status < 400) {
    throw new Error(`Failed to download file: refused HTTP ${response.status} redirect from ${base} to protect API credentials`);
  }

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  if (!response.ok) {
    const data = await response.text();
    throw new Error(formatHttpError("Failed to download file", response.status, data));
  }

  const contentLength = response.headers.get("content-length");
  if (contentLength && parseInt(contentLength, 10) > MAX_DOWNLOAD_SIZE) {
    throw new Error(`File too large: ${contentLength} bytes (max ${MAX_DOWNLOAD_SIZE})`);
  }

  const arrayBuffer = await response.arrayBuffer();
  const buffer = Buffer.from(arrayBuffer);

  // Create parent dirs for the output path. Re-authorize after mkdir when confined to allowedRoots
  // so no symlink race can slip between check and write.
  const parentDir = path.dirname(saveTo);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }
  const finalSaveTo = allowedRoots
    ? authorizeLocalFilePath(saveTo, { allowedRoots, mode: "write", rejectSymlinks: true })
    : saveTo;
  const targetStat = lstatOrNull(finalSaveTo);
  if (targetStat?.isSymbolicLink()) {
    throw new Error(`Refusing symlink in output path: ${finalSaveTo}`);
  }

  try {
    fs.writeFileSync(finalSaveTo, buffer, useExclusive ? { flag: "wx" } : undefined);
  } catch (err) {
    if (useExclusive && (err as NodeJS.ErrnoException).code === "EEXIST") {
      throw new Error(`File already exists: ${finalSaveTo} (pass overwrite: true to replace it)`);
    }
    throw err;
  }

  return {
    savedTo: finalSaveTo,
    size: buffer.length,
    mimeType: response.headers.get("content-type"),
  };
}

const IMAGE_EXTENSIONS = new Set([".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp", ".ico"]);

/**
 * Build a markdown link for a file URL.
 * Returns `![name](url)` for images, `[name](url)` for other files.
 */
export function buildMarkdownLink(fileUrl: string, storageBaseUrl: string, filename?: string): string {
  const base = normalizeBaseUrl(storageBaseUrl);
  const normalizedFileUrl = fileUrl.startsWith("/") ? fileUrl : `/${fileUrl}`;
  const fullUrl = (fileUrl.startsWith("http://") || fileUrl.startsWith("https://")) ? fileUrl : `${base}${normalizedFileUrl}`;
  const name = filename || path.basename(new URL(fullUrl).pathname);
  const safeName = name.replace(/[\[\]()]/g, "\\$&");
  const ext = path.extname(name).toLowerCase();
  // fullUrl is not escaped — storage URLs are server-generated (UUID-based paths
  // like /files/641/1770646021425_019c42ba.png) and never contain parentheses.
  // Escaping would break the URL for renderers that don't decode %29 in href.
  if (IMAGE_EXTENSIONS.has(ext)) {
    return `![${safeName}](${fullUrl})`;
  }
  return `[${safeName}](${fullUrl})`;
}

export interface UploadedAttachment {
  path: string;
  url: string;
  markdown: string;
  metadata: UploadFileMetadata;
}

export interface UploadAttachmentsParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  storageBaseUrl: string;
  attachmentPaths: string[];
  /** When set (always in MCP), restricts uploads to resolved paths inside these workspace roots. */
  allowedRoots?: string[];
  debug?: boolean;
}

/**
 * Upload a list of local files to storage and return one markdown link per file.
 *
 * Shared by both the CLI `--attach` flag and the MCP `attachments` parameter so
 * that the two surfaces produce identical output. Uploads are sequential (not
 * parallel) so that on failure of file N, the error from `uploadFile` (which
 * includes the resolved path, e.g. `File not found: /abs/path`) pinpoints
 * which file failed. Note: any files already uploaded successfully before
 * the failure remain on the storage server; a retry of the same call will
 * re-upload them.
 *
 * Returns an empty array if `attachmentPaths` is empty (callers don't have to
 * guard).
 */
export async function uploadAttachments(params: UploadAttachmentsParams): Promise<UploadedAttachment[]> {
  const { apiKey, orgScope, storageBaseUrl, attachmentPaths, allowedRoots, debug } = params;
  if (!attachmentPaths || attachmentPaths.length === 0) {
    return [];
  }
  const out: UploadedAttachment[] = [];
  for (const attachmentPath of attachmentPaths) {
    const result = await uploadFile({
      apiKey,
      orgScope,
      storageBaseUrl,
      filePath: attachmentPath,
      allowedRoots,
      debug,
    });
    const markdown = buildMarkdownLink(result.url, storageBaseUrl, result.metadata.originalName);
    out.push({
      path: attachmentPath,
      url: result.url,
      markdown,
      metadata: result.metadata,
    });
  }
  return out;
}

/**
 * Append uploaded-attachment markdown links to a body of content.
 *
 * - If `attachments` is empty, returns `content` unchanged.
 * - If `content` is empty/whitespace, returns just the links.
 * - Otherwise: `${content}\n\n${links joined by \n}`.
 *
 * One link per line keeps the renderer happy whether the surface is GFM
 * (which collapses adjacent lines) or strict CommonMark.
 */
export function appendAttachmentsToContent(content: string, attachments: UploadedAttachment[]): string {
  if (!attachments || attachments.length === 0) {
    return content;
  }
  const links = attachments.map((a) => a.markdown).join("\n");
  if (!content || !content.trim()) {
    return links;
  }
  return `${content}\n\n${links}`;
}
