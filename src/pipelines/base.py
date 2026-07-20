"""Reusable pipeline base class.

A "pipeline" in KadalonAI is a named, ordered sequence of ``Step`` objects
that operate on a shared ``PipelineContext``. The base class wires up
logging, timing, error handling, and a JSON summary at the end.

The pattern is deliberately simple so the same machinery works for training,
inference, and enhancement-impact analysis without any framework dependency.
"""

from __future__ import annotations

import abc
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PipelineContext:
    """Shared mutable state passed between steps in a pipeline.

    Each step reads the keys it needs and writes results back. Steps should
    not assume other steps have run unless they're declared as upstream.
    """

    config: Dict[str, Any] = field(default_factory=dict)
    artifacts: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def record_error(self, message: str) -> None:
        self.errors.append(message)
        logger.error(message)


class Step(abc.ABC):
    """A single unit of work in a pipeline.

    Subclasses override :meth:`run` to perform their work. Override
    :meth:`name` for a stable, log-friendly identifier.
    """

    name: str = "step"

    @abc.abstractmethod
    def run(self, context: PipelineContext) -> PipelineContext:
        """Execute the step, mutating and returning the context."""


class Pipeline(abc.ABC):
    """Base class for KadalonAI pipelines.

    Subclasses define :meth:`steps` (an ordered list) and :meth:`name`. The
    :meth:`run` method executes every step in order, logs timing, and writes
    a JSON summary to ``output_dir`` if provided.
    """

    name: str = "pipeline"

    def __init__(self, output_dir: Optional[str | Path] = None) -> None:
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    @abc.abstractmethod
    def steps(self) -> List[Step]:
        """Return the ordered list of steps for this pipeline."""

    def run(self, context: Optional[PipelineContext] = None) -> PipelineContext:
        """Execute every step, returning the populated context.

        Errors are accumulated in ``context.errors`` rather than raised
        immediately, so partial results survive for inspection. The pipeline
        is considered failed if any step raised.
        """
        if context is None:
            context = PipelineContext()

        logger.info("Pipeline %s starting", self.name)
        t_start = time.perf_counter()
        step_times: Dict[str, float] = {}

        for step in self.steps():
            logger.info("  -> %s", step.name)
            t0 = time.perf_counter()
            try:
                context = step.run(context)
            except Exception as exc:  # noqa: BLE001
                context.record_error(f"Step {step.name} failed: {exc}")
                logger.exception("Step %s raised", step.name)
            step_times[step.name] = (time.perf_counter() - t0) * 1000.0

        total = (time.perf_counter() - t_start) * 1000.0
        context.metrics.setdefault("_timing", {}).update({
            "total_ms": total,
            "per_step_ms": step_times,
        })

        if self.output_dir:
            summary_path = self.output_dir / f"{self.name}_summary.json"
            summary = {
                "pipeline": self.name,
                "success": not context.errors,
                "errors": context.errors,
                "metrics": context.metrics,
            }
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            logger.info("Wrote pipeline summary to %s", summary_path)

        status = "OK" if not context.errors else f"FAILED ({len(context.errors)} errors)"
        logger.info("Pipeline %s: %s in %.1fms", self.name, status, total)
        return context
