"""Harbor Codex agent subclass that passes the task prompt via stdin.

Upstream Harbor's ``Codex.run()`` passes the entire prompt as a CLI argument
(``codex exec ... -- <escaped_instruction>``), exposing task keywords (such as
``simpleFoam``, ``mpirun``, ``gmsh``) in ``/proc/<pid>/cmdline`` for both the
outer shell and the ``codex`` process. Any command-line pattern kill inside the
container (``pkill -f`` or ``ps ... args | grep ... | kill``) then terminates
the agent itself with exit code 143 (SIGTERM).

``StdinCodex`` keeps all upstream ``Codex`` behavior (auth, MCP config, skills,
resume/load trajectories, session capture, cleanup) and rewrites only the
``codex exec`` invocation to upload the prompt into ``$CODEX_HOME/prompt.txt``
and feed it via ``-- - < <prompt_path>``.
"""

from __future__ import annotations

import shlex
from typing import Any

from harbor.agents.installed.codex import Codex
from harbor.environments.base import BaseEnvironment

_EXEC_MARKER = "codex exec "
_PROMPT_SEP = " -- "
_TEE_SEP = " 2>&1 </dev/null | tee "


def _rewrite_codex_exec_command(
    command: str,
    remote_prompt_path: str,
) -> tuple[str, str] | None:
    """Extract the prompt from a Harbor ``codex exec`` shell command.

    Returns ``(prompt_text, rewritten_command)`` when ``command`` matches the
    upstream ``Codex.run()`` launch shape, or ``None`` for non-exec commands
    (setup, directory creation, session copy).
    """
    if _EXEC_MARKER not in command or _PROMPT_SEP not in command or _TEE_SEP not in command:
        return None

    prefix, rest = command.split(_PROMPT_SEP, 1)
    if _EXEC_MARKER not in prefix:
        return None

    quoted_instruction, tee_target = rest.rsplit(_TEE_SEP, 1)
    tokens = shlex.split(quoted_instruction)
    if len(tokens) != 1:
        return None

    prompt_text = tokens[0]
    rewritten = (
        f"{prefix} -- - < {shlex.quote(remote_prompt_path)} 2>&1 | tee {tee_target}"
    )
    return prompt_text, rewritten


class StdinCodex(Codex):
    """Codex agent that delivers the prompt via stdin instead of CLI argv."""

    async def exec_as_agent(
        self,
        environment: BaseEnvironment,
        command: str,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> Any:
        remote_prompt_path = (self._REMOTE_CODEX_HOME / "prompt.txt").as_posix()
        parsed = _rewrite_codex_exec_command(command, remote_prompt_path)
        if parsed is not None:
            prompt_text, rewritten_command = parsed
            await self._upload_config_text(
                environment,
                content=prompt_text,
                remote_path=remote_prompt_path,
                filename="prompt.txt",
            )
            self.logger.debug(
                "StdinCodex: uploaded %d-char prompt to %s (removed from argv)",
                len(prompt_text),
                remote_prompt_path,
            )
            command = rewritten_command

        return await super().exec_as_agent(
            environment,
            command=command,
            env=env,
            cwd=cwd,
            timeout_sec=timeout_sec,
        )
