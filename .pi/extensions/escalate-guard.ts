/**
 * escalate-guard — role gate + circuit breaker.
 *
 * 1. Orchestrator (deepseek-v4.1-flash) must read the three workflow skills before
 *    any other tool. Then it may not edit code (only `.agent_todo.md`).
 * 2. While .ESCALATE_LOCK exists, all edit/write calls are blocked.
 *
 * Loaded from .pi/extensions/ (project extension). Nothing else is touched.
 */

import { existsSync, rmSync } from "node:fs";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const LOCK_NAME = ".ESCALATE_LOCK";
const PACKET_NAME = ".escalate_packet.txt";
const TODO_NAME = ".agent_todo.md";
const GUARDED = /^(edit|write|multi_edit|apply_patch|str_replace)$/;
const ORCHESTRATOR = /deepseek-v4\.1-flash/i;

const REQUIRED = [
  "agents/skills/worker/SKILL.md",
  "agents/skills/consult-carbon/SKILL.md",
  "agents/skills/consult-fable/SKILL.md",
];
const readSkills = new Set<string>();

export default function (pi: ExtensionAPI) {
  const lockPath = (cwd: string) => join(cwd, LOCK_NAME);

  pi.on("session_start", () => readSkills.clear());

  pi.on("tool_call", (event, ctx) => {
    const input = event.input as Record<string, unknown> | undefined;
    const target = typeof input?.path === "string" ? input.path.replace(/\\/g, "/") : "";
    const isOrchestrator = ORCHESTRATOR.test(ctx.model?.id ?? "");

    if (isOrchestrator) {
      if (event.toolName === "read") {
        for (const suffix of REQUIRED) {
          if (target.endsWith(suffix)) readSkills.add(suffix);
        }
        return;
      }
      if (readSkills.size < REQUIRED.length) {
        const missing = REQUIRED.filter((s) => !readSkills.has(s)).map((s) => `~/.${s}`);
        return {
          block: true,
          reason:
            "Read the workflow skills first (one `read` each), then retry: " +
            missing.join(", ") +
            ". No planning, delegation, or edits before that.",
        };
      }
      if (GUARDED.test(event.toolName) && target.split("/").pop() !== TODO_NAME) {
        ctx.ui.notify("Orchestrator blocked from editing code — delegate to the coder.", "warning");
        return {
          block: true,
          reason:
            "You are the orchestrator (DeepSeek V4.1 Flash): never edit code. " +
            "Send one micro-step to the Haiku coder, run ./scripts/verify.sh, and review the diff. " +
            "Only .agent_todo.md may be written directly.",
        };
      }
    }

    if (!GUARDED.test(event.toolName)) return;
    const lock = lockPath(ctx.cwd);
    if (!existsSync(lock)) return;
    const packet = join(ctx.cwd, PACKET_NAME);
    const hint = existsSync(packet) ? ` Read ${PACKET_NAME} first.` : "";
    ctx.ui.notify(`Blocked ${event.toolName}: ${LOCK_NAME} is active.`, "warning");
    return {
      block: true,
      reason:
        `${LOCK_NAME} is active: no edits until the consult is resolved.${hint} ` +
        "Run the orchestrator's consult brief through Carbon/Fable, apply PATCH_SPEC via the coder, " +
        `then /unlock (or remove ${LOCK_NAME}) and re-run ./scripts/verify.sh.`,
    };
  });

  pi.registerCommand("unlock", {
    description: "Remove .ESCALATE_LOCK after a consult PATCH_SPEC was applied and verified",
    handler: async (_args, ctx) => {
      const lock = lockPath(ctx.cwd);
      if (!existsSync(lock)) {
        ctx.ui.notify(`No ${LOCK_NAME} present.`, "info");
        return;
      }
      rmSync(lock, { force: true });
      ctx.ui.notify(`Removed ${LOCK_NAME}. Re-run ./scripts/verify.sh.`, "info");
    },
  });
}
