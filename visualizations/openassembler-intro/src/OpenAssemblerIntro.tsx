import React from "react";
import { linearTiming, TransitionSeries } from "@remotion/transitions";
import { fade } from "@remotion/transitions/fade";
import { slide } from "@remotion/transitions/slide";
import { CliWorkflowScene } from "./scenes/CliWorkflowScene";
import { IntroScene } from "./scenes/IntroScene";
import { OutroScene } from "./scenes/OutroScene";
import { PipelineScene } from "./scenes/PipelineScene";
import { SpeedupsScene } from "./scenes/SpeedupsScene";

export const INTRO_FPS = 30;
export const TRANSITION_FRAMES = 15;

export const SCENE_DURATIONS = {
  intro: 120,
  cli: 180,
  pipeline: 135,
  speedups: 180,
  outro: 135,
} as const;

export const TOTAL_INTRO_FRAMES =
  SCENE_DURATIONS.intro +
  SCENE_DURATIONS.cli +
  SCENE_DURATIONS.pipeline +
  SCENE_DURATIONS.speedups +
  SCENE_DURATIONS.outro -
  4 * TRANSITION_FRAMES;

export const OpenAssemblerIntro: React.FC = () => {
  return (
    <TransitionSeries>
      <TransitionSeries.Sequence
        name="01 Intro"
        durationInFrames={SCENE_DURATIONS.intro}
      >
        <IntroScene />
      </TransitionSeries.Sequence>

      <TransitionSeries.Transition
        presentation={fade()}
        timing={linearTiming({ durationInFrames: TRANSITION_FRAMES })}
      />

      <TransitionSeries.Sequence
        name="02 CLI Workflow"
        durationInFrames={SCENE_DURATIONS.cli}
      >
        <CliWorkflowScene />
      </TransitionSeries.Sequence>

      <TransitionSeries.Transition
        presentation={slide({ direction: "from-right" })}
        timing={linearTiming({ durationInFrames: TRANSITION_FRAMES })}
      />

      <TransitionSeries.Sequence
        name="03 Native Pipeline"
        durationInFrames={SCENE_DURATIONS.pipeline}
      >
        <PipelineScene />
      </TransitionSeries.Sequence>

      <TransitionSeries.Transition
        presentation={fade()}
        timing={linearTiming({ durationInFrames: TRANSITION_FRAMES })}
      />

      <TransitionSeries.Sequence
        name="04 A100 Speedups"
        durationInFrames={SCENE_DURATIONS.speedups}
      >
        <SpeedupsScene />
      </TransitionSeries.Sequence>

      <TransitionSeries.Transition
        presentation={slide({ direction: "from-bottom" })}
        timing={linearTiming({ durationInFrames: TRANSITION_FRAMES })}
      />

      <TransitionSeries.Sequence
        name="05 Get Started"
        durationInFrames={SCENE_DURATIONS.outro}
      >
        <OutroScene />
      </TransitionSeries.Sequence>
    </TransitionSeries>
  );
};
