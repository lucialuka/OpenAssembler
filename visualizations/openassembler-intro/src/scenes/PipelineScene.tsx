import React from "react";
import {
  AbsoluteFill,
  Easing,
  interpolate,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { Backdrop } from "../components/Backdrop";
import { displayFont, monoFont, sansFont } from "../fonts";
import { COLORS } from "../theme";

type Stage = {
  readonly step: string;
  readonly title: string;
  readonly detail: string;
  readonly accent: string;
  readonly delaySec: number;
};

const STAGES: readonly Stage[] = [
  {
    step: "STEP 1",
    title: "PyTorch ML Repo",
    detail: "train.py / model.py\nZero-config AST discovery",
    accent: COLORS.cyan,
    delaySec: 0.2,
  },
  {
    step: "STEP 2",
    title: "FX Graph & AD",
    detail: "CPU torch.fx capture\nDifferentiation & graph plan",
    accent: "#60A5FA",
    delaySec: 0.7,
  },
  {
    step: "STEP 3",
    title: "OA SM80 Backend",
    detail: "Instruction selection\nRegister alloc & scheduling",
    accent: COLORS.emeraldBright,
    delaySec: 1.2,
  },
  {
    step: "STEP 4",
    title: "A100 SASS & Cubin",
    detail: "OA-owned GPU machine code\nCUDA driver graph replay",
    accent: COLORS.emerald,
    delaySec: 1.7,
  },
];

const StageCard: React.FC<{ readonly stage: Stage }> = ({ stage }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const start = stage.delaySec * fps;

  const opacity = interpolate(frame, [start, start + 0.45 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const translateY = interpolate(frame, [start, start + 0.45 * fps], [28, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.bezier(0.16, 1, 0.3, 1),
  });

  return (
    <div
      style={{
        flex: 1,
        opacity,
        translate: `0px ${translateY}px`,
        backgroundColor: COLORS.card,
        border: `1.5px solid ${stage.accent}55`,
        borderRadius: 24,
        padding: "36px 28px",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
        minHeight: 330,
        boxShadow: `0 18px 60px ${stage.accent}18`,
      }}
    >
      <div>
        <div
          style={{
            fontFamily: monoFont,
            fontSize: 18,
            fontWeight: 700,
            color: stage.accent,
            letterSpacing: "0.1em",
            marginBottom: 16,
          }}
        >
          {stage.step}
        </div>
        <h3
          style={{
            margin: 0,
            fontFamily: displayFont,
            fontSize: 38,
            fontWeight: 700,
            lineHeight: 1.15,
            color: COLORS.text,
          }}
        >
          {stage.title}
        </h3>
      </div>

      <p
        style={{
          margin: "24px 0 0 0",
          fontFamily: sansFont,
          fontSize: 25,
          lineHeight: 1.48,
          color: COLORS.textMuted,
          whiteSpace: "pre-line",
        }}
      >
        {stage.detail}
      </p>
    </div>
  );
};

export const PipelineScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const headerOpacity = interpolate(frame, [0, 0.4 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const footerOpacity = interpolate(frame, [2.1 * fps, 2.7 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <AbsoluteFill>
      <Backdrop />
      <AbsoluteFill
        style={{
          padding: "96px 110px",
          justifyContent: "space-between",
        }}
      >
        <div style={{ opacity: headerOpacity }}>
          <div
            style={{
              fontFamily: monoFont,
              fontSize: 22,
              fontWeight: 600,
              color: COLORS.emeraldBright,
              letterSpacing: "0.1em",
              marginBottom: 10,
            }}
          >
            02 · FULL COMPILER OWNERSHIP
          </div>
          <h2
            style={{
              margin: 0,
              fontFamily: displayFont,
              fontSize: 66,
              fontWeight: 700,
              color: COLORS.text,
              letterSpacing: "-0.02em",
            }}
          >
            From Python model graphs to native A100 SASS
          </h2>
        </div>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 22,
            marginTop: 20,
          }}
        >
          {STAGES.map((stage, index) => (
            <React.Fragment key={stage.step}>
              <StageCard stage={stage} />
              {index < STAGES.length - 1 ? (
                <div
                  style={{
                    fontFamily: monoFont,
                    fontSize: 34,
                    fontWeight: 700,
                    color: COLORS.emeraldBright,
                    opacity: interpolate(
                      frame,
                      [(stage.delaySec + 0.35) * fps, (stage.delaySec + 0.65) * fps],
                      [0, 1],
                      { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
                    ),
                  }}
                >
                  →
                </div>
              ) : null}
            </React.Fragment>
          ))}
        </div>

        <div
          style={{
            opacity: footerOpacity,
            display: "flex",
            justifyContent: "center",
          }}
        >
          <div
            style={{
              fontFamily: sansFont,
              fontSize: 28,
              fontWeight: 500,
              color: COLORS.text,
              backgroundColor: "rgba(16, 185, 129, 0.12)",
              border: `1px solid ${COLORS.emerald}4D`,
              padding: "16px 34px",
              borderRadius: 16,
            }}
          >
            Every executed GPU instruction is generated by OpenAssembler —{" "}
            <span style={{ color: COLORS.emeraldBright, fontWeight: 700 }}>
              no Triton, Inductor, or ptxas fallback
            </span>
          </div>
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
