/**
 * Pages keep the `message` of whatever the API layer threw: "404 video not found", "502 Bad Gateway", or the
 * browser's own "Failed to fetch". This turns it into a title and a next step a person can act on.
 * The original text stays available as `raw` for whoever is debugging.
 */
export type ErrorKind = "offline" | "notfound" | "notready" | "auth" | "server" | "other";

export interface ExplainedError {
  kind: ErrorKind;
  title: string;
  detail: string;
  /** The original message, or null when `detail` already quotes what the server said. */
  raw: string | null;
}

// What browsers put in the TypeError when a request never got a response (Chromium, Safari, Firefox).
const NO_RESPONSE = /failed to fetch|load failed|networkerror|network request failed/i;
// A proxy in front of the API (the Vite dev server, nginx in the docker stack) answers with one of these,
// and nothing but the standard reason phrase, when the API itself is down.
const GATEWAY: Record<number, string> = { 502: "bad gateway", 503: "service unavailable", 504: "gateway timeout" };
// The API writes some details for people (in Chinese) and some for developers ("video not found").
const FOR_PEOPLE = /[\u4e00-\u9fff]/;

export function explainError(message: string, what = "内容"): ExplainedError {
  const raw = message.trim();
  const m = /^(\d{3})\b\s*([\s\S]*)$/.exec(raw);
  const status = m ? Number(m[1]) : null;
  const rest = (m ? m[2] : raw).trim();
  const said = FOR_PEOPLE.test(rest) ? rest : null;
  const make = (kind: ErrorKind, title: string, detail: string): ExplainedError => ({ kind, title, detail, raw: rest && !detail.includes(rest) ? raw : null });

  if (NO_RESPONSE.test(raw) || (status !== null && status in GATEWAY && (!rest || rest.toLowerCase() === GATEWAY[status])))
    return make("offline", "连接不上分析服务", "后端没有响应。请确认分析服务已经启动，然后重试。");
  if (status === 404 && /not available yet|not probed yet/i.test(rest))
    return make("notready", "分析结果还没准备好", `这个视频的分析还没有完成，完成后才能查看${what}。`);
  // Pages that load several things for one video (the report) still name the video when that is what is missing.
  if (status === 404) return make("notfound", `找不到这个${/^video\b/i.test(rest) ? "视频" : what}`, said ?? "它可能已经被删除，或者链接里的编号不对。");
  if (status === 401) return make("auth", "登录已过期", said ?? "请重新登录后再试。");
  if (status === 403) return make("auth", `没有权限查看这个${what}`, said ?? "它属于另一个账号。");
  if (status !== null && status >= 500) return make("server", "分析服务出错了", said ?? (rest ? `服务返回 ${status}：${rest}` : `服务返回 ${status}。`));
  return make("other", `无法加载${what}`, rest || "未知错误");
}

/** One line for inline use, after "保存失败：" and the like. */
export function briefError(message: string): string {
  const text = message.trim();
  if (explainError(text).kind === "offline") return "连接不上分析服务，请确认后端已经启动";
  // A detail the server wrote for people reads better without its status code.
  const m = /^\d{3}\s+([\s\S]+)$/.exec(text);
  return m && FOR_PEOPLE.test(m[1]) ? m[1] : text;
}
