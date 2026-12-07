"""AgentsManager: runs the podcast-writing agents in an ag2 workflow channel.

The ContentSummarizerAgent reads the source content once and saves its summary and
its facts in the shared state; the other agents work from the shared state, which
their prompts show (see ``state``), and never read the content.

The agents route the conversation themselves: a tool that ends an agent's part
returns a ``Handoff`` to the next agent (or ``Finish`` to end, which only the
PostProducerAgent does). The first handoff of a turn decides who speaks next, so a
tool that only fetches something, like the ScriptGeneratorAgent's question about the
content, returns its result instead. A turn that ends without a handoff goes to the
PlannerAgent, which coordinates the run; the planner's own messages without a handoff
are instructions for the ScriptGeneratorAgent. (ag2 never routes a turn back to the
agent that just spoke: the hub does not deliver an envelope to its own sender.)
"""

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.knowledge import MemoryKnowledgeStore
from ag2.network import (
    EV_CHANNEL_CLOSED,
    EV_PACKET,
    EV_TEXT,
    AgentTarget,
    BaseHubListener,
    Envelope,
    FromSpeaker,
    Hub,
    Transition,
    TransitionGraph,
)

from neuralnoise.models import SharedContext
from neuralnoise.prompt_manager import PromptManager, PromptType
from neuralnoise.studio.agents.content_analyzer_agent import (
    create_content_analyzer_agent,
)
from neuralnoise.studio.agents.content_summarizer_agent import (
    create_content_expert,
    create_content_summarizer_agent,
)
from neuralnoise.studio.agents.editor_agent import create_editor_agent
from neuralnoise.studio.agents.planner_agent import create_planner_agent
from neuralnoise.studio.agents.post_producer_agent import create_post_producer_agent
from neuralnoise.studio.agents.script_generator_agent import (
    create_script_generator_agent,
)
from neuralnoise.studio.agents.sponsor_agent import create_sponsor_agent
from neuralnoise.studio.agents.state import (
    CONTENT_ANALYZER,
    CONTENT_SUMMARIZER,
    EDITOR,
    PLANNER,
    POST_PRODUCER,
    SCRIPT_GENERATOR,
    SPONSOR,
    shared_context,
)

logger = logging.getLogger(__name__)

PRODUCER = "Producer"


class AgentTurnError(RuntimeError):
    """An agent's turn failed (for example, the model API returned an error)."""


@dataclass
class WorkflowResult:
    state: SharedContext
    transcript: list[dict[str, Any]] = field(default_factory=list)
    close_reason: str = ""


class _TurnFailureListener(BaseHubListener):
    """Closes the channel as soon as a turn fails, instead of waiting for the
    workflow's stall timeout."""

    def __init__(self, hub: Hub) -> None:
        self.hub = hub
        self.error: BaseException | None = None
        self.agent = ""

    async def on_turn_failed(
        self, channel_id: str, agent_id: str, _envelope_id: str, exc: BaseException
    ) -> None:
        self.agent = self.hub.name_for(agent_id)
        logger.error("Turn of %s failed: %s", self.agent, exc)
        self.error = exc
        await self.hub.close_channel(channel_id, reason="turn_failed")


class AgentsManager:
    def __init__(
        self,
        config: ModelConfig | Mapping[str, ModelConfig],
        prompt_manager: PromptManager,
        sponsor_break: bool = False,
        max_turns: int = 200,
        timeout: float = 3600.0,
    ) -> None:
        """
        Args:
            config: Model configuration for every agent, or one per agent name.
            prompt_manager: Source of the agents' system prompts.
            sponsor_break: Add the SponsorAgent, which writes an ad read (the show
                has sponsors).
            max_turns: Maximum number of turns before the run is stopped.
            timeout: Maximum number of seconds the whole run may take.
        """
        self.config = config
        self.prompt_manager = prompt_manager
        self.sponsor_break = sponsor_break
        self.max_turns = max_turns
        self.timeout = timeout

    def _config_for(self, name: str) -> ModelConfig:
        if isinstance(self.config, Mapping):
            return self.config[name]
        return self.config

    def create_agents(self, content: str) -> list[Agent[Any]]:
        prompt = self.prompt_manager.get_prompt
        summarizer = (
            prompt(PromptType.CONTENT_SUMMARIZER),
            content,
            self._config_for(CONTENT_SUMMARIZER),
        )
        agents = [
            create_content_summarizer_agent(*summarizer),
            create_content_analyzer_agent(
                prompt(PromptType.CONTENT_ANALYZER), self._config_for(CONTENT_ANALYZER)
            ),
            create_planner_agent(
                prompt(PromptType.PLANNER),
                self._config_for(PLANNER),
                sponsor_break=self.sponsor_break,
            ),
            create_script_generator_agent(
                prompt(PromptType.SCRIPT_GENERATOR),
                self._config_for(SCRIPT_GENERATOR),
                create_content_expert(*summarizer),
            ),
            create_editor_agent(prompt(PromptType.EDITOR), self._config_for(EDITOR)),
            create_post_producer_agent(
                prompt(PromptType.POST_PRODUCER), self._config_for(POST_PRODUCER)
            ),
        ]
        if self.sponsor_break:
            agents.append(
                create_sponsor_agent(
                    prompt(PromptType.SPONSOR), self._config_for(SPONSOR)
                )
            )
        return agents

    def run(self, content: str, initial_message: str) -> WorkflowResult:
        """Write the podcast script for ``content``."""
        return asyncio.run(self.arun(content, initial_message))

    async def arun(self, content: str, initial_message: str) -> WorkflowResult:
        hub = await Hub.open(MemoryKnowledgeStore(), ttl_sweep_interval=0)
        try:
            return await self._run_on_hub(hub, content, initial_message)
        finally:
            await hub.close()

    async def _run_on_hub(
        self, hub: Hub, content: str, initial_message: str
    ) -> WorkflowResult:
        failures = _TurnFailureListener(hub)
        hub.register_listener(failures)

        producer = await hub.register(Agent(PRODUCER), attach_plugin=False)
        agent_ids = {
            agent.name: (await hub.register(agent, attach_plugin=False)).agent_id
            for agent in self.create_agents(content)
        }
        graph = TransitionGraph(
            initial_speaker=producer.agent_id,
            transitions=[
                Transition(
                    when=FromSpeaker(producer.agent_id),
                    then=AgentTarget(agent_ids[CONTENT_SUMMARIZER]),
                ),
                Transition(
                    when=FromSpeaker(agent_ids[PLANNER]),
                    then=AgentTarget(agent_ids[SCRIPT_GENERATOR]),
                ),
            ],
            default_target=AgentTarget(agent_ids[PLANNER]),
            max_turns=self.max_turns,
        )
        channel = await producer.open(
            type="workflow",
            target=list(agent_ids.values()),
            knobs={"graph": graph.to_dict()},
        )
        await channel.send(initial_message)

        closed = await producer.wait_for_channel_event(
            channel_id=channel.channel_id,
            predicate=lambda envelope: envelope.event_type == EV_CHANNEL_CLOSED,
            timeout=self.timeout,
        )
        if failures.error is not None:
            raise AgentTurnError(
                f"{failures.agent} failed: {failures.error}"
            ) from failures.error

        close_reason = str(closed.event_data.get("reason", ""))
        if close_reason != "finished":
            logger.warning("The agents stopped early: %s", close_reason)

        envelopes = await hub.read_wal(channel.channel_id)
        return WorkflowResult(
            state=shared_context(hub.adapter_state(channel.channel_id)),
            transcript=[_transcript_entry(hub, e) for e in envelopes if _is_turn(e)],
            close_reason=close_reason,
        )


def _is_turn(envelope: Envelope) -> bool:
    return envelope.event_type in (EV_TEXT, EV_PACKET)


def _transcript_entry(hub: Hub, envelope: Envelope) -> dict[str, Any]:
    data = envelope.event_data
    return {
        "speaker": hub.name_for(envelope.sender_id),
        "text": data.get("text", data.get("body", "")),
        "routing": data.get("routing"),
    }
