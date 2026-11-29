import { describe, expect, it } from "vitest";
import { briefError, explainError } from "./errors";

describe("explainError", () => {
  it("treats a request without a response as the service being down, in every browser's wording", () => {
    for (const msg of ["Failed to fetch", "Load failed", "NetworkError when attempting to fetch resource."]) {
      expect(explainError(msg, "视频").kind).toBe("offline");
    }
  });

  it("treats a bare gateway error from the proxy as the service being down", () => {
    expect(explainError("502 Bad Gateway").kind).toBe("offline");
    expect(explainError("503 Service Unavailable").kind).toBe("offline");
    expect(explainError("504").kind).toBe("offline");
  });

  it("keeps a 503 the API itself explained as a server error with that explanation", () => {
    const e = explainError("503 没有配置 AI 教练的模型密钥");
    expect(e.kind).toBe("server");
    expect(e.detail).toBe("没有配置 AI 教练的模型密钥");
  });

  it("names the missing thing on a 404 and hides the developer wording", () => {
    const e = explainError("404 video not found", "视频");
    expect(e).toMatchObject({ kind: "notfound", title: "找不到这个视频", raw: "404 video not found" });
    expect(e.detail).not.toMatch(/not found/);
  });

  it("names the video when a page that loads more than the video cannot find it", () => {
    expect(explainError("404 video not found", "报告").title).toBe("找不到这个视频");
    expect(explainError("404 video demo_x not found", "报告").title).toBe("找不到这个视频");
    expect(explainError("404 job not found", "分析任务").title).toBe("找不到这个分析任务");
  });

  it("keeps a 404 detail that was written for people", () => {
    expect(explainError("404 演示档案里没有「小王」", "档案")).toMatchObject({ detail: "演示档案里没有「小王」", raw: null });
  });

  it("offers the original message only when the explanation does not already quote it", () => {
    expect(explainError("Failed to fetch").raw).toBe("Failed to fetch");
    expect(explainError("502 Bad Gateway").raw).toBe("502 Bad Gateway");
    expect(explainError("500 boom").raw).toBeNull();
    expect(explainError("500").raw).toBeNull();
  });

  it("tells an unfinished analysis apart from a missing video", () => {
    expect(explainError("404 events not available yet", "报告")).toMatchObject({ kind: "notready", title: "分析结果还没准备好" });
    expect(explainError("404 video not probed yet").kind).toBe("notready");
  });

  it("covers sign-in, permission and server failures", () => {
    expect(explainError("401 请先登录")).toMatchObject({ kind: "auth", detail: "请先登录" });
    expect(explainError("403 Forbidden", "档案")).toMatchObject({ kind: "auth", title: "没有权限查看这个档案" });
    expect(explainError("500 boom")).toMatchObject({ kind: "server", detail: "服务返回 500：boom" });
    expect(explainError("500")).toMatchObject({ kind: "server", detail: "服务返回 500。" });
  });

  it("shortens a message for inline use", () => {
    expect(briefError("Failed to fetch")).toBe("连接不上分析服务，请确认后端已经启动");
    expect(briefError("502 Bad Gateway")).toBe("连接不上分析服务，请确认后端已经启动");
    expect(briefError("429 同时排队或分析中的任务最多 2 个，请等前面的完成")).toBe("同时排队或分析中的任务最多 2 个，请等前面的完成");
    expect(briefError("422 bad corners: collinear")).toBe("422 bad corners: collinear");
    expect(briefError("视频超过 500 MB 上限")).toBe("视频超过 500 MB 上限");
  });

  it("passes anything else through under a generic title", () => {
    expect(explainError("422 四个角点无效（共线或重复）", "标定")).toMatchObject({ kind: "other", title: "无法加载标定", detail: "四个角点无效（共线或重复）" });
    expect(explainError("  ")).toMatchObject({ kind: "other", detail: "未知错误" });
  });
});
