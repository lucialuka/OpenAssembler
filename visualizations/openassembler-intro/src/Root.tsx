import { Composition, Folder } from "remotion";
import {
  INTRO_FPS,
  OpenAssemblerIntro,
  SCENE_DURATIONS,
  TOTAL_INTRO_FRAMES,
} from "./OpenAssemblerIntro";
import { CliWorkflowScene } from "./scenes/CliWorkflowScene";
import { IntroScene } from "./scenes/IntroScene";
import { OutroScene } from "./scenes/OutroScene";
import { PipelineScene } from "./scenes/PipelineScene";
import { SpeedupsScene } from "./scenes/SpeedupsScene";

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="OpenAssemblerIntro"
        component={OpenAssemblerIntro}
        durationInFrames={TOTAL_INTRO_FRAMES}
        fps={INTRO_FPS}
        width={1920}
        height={1080}
      />
      <Folder name="Scenes">
        <Composition
          id="IntroScene"
          component={IntroScene}
          durationInFrames={SCENE_DURATIONS.intro}
          fps={INTRO_FPS}
          width={1920}
          height={1080}
        />
        <Composition
          id="CliWorkflowScene"
          component={CliWorkflowScene}
          durationInFrames={SCENE_DURATIONS.cli}
          fps={INTRO_FPS}
          width={1920}
          height={1080}
        />
        <Composition
          id="PipelineScene"
          component={PipelineScene}
          durationInFrames={SCENE_DURATIONS.pipeline}
          fps={INTRO_FPS}
          width={1920}
          height={1080}
        />
        <Composition
          id="SpeedupsScene"
          component={SpeedupsScene}
          durationInFrames={SCENE_DURATIONS.speedups}
          fps={INTRO_FPS}
          width={1920}
          height={1080}
        />
        <Composition
          id="OutroScene"
          component={OutroScene}
          durationInFrames={SCENE_DURATIONS.outro}
          fps={INTRO_FPS}
          width={1920}
          height={1080}
        />
      </Folder>
    </>
  );
};
