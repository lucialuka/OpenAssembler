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

type TerminalCommand = {
  readonly prompt: string;
  readonly command: string;
  readonly startSec: number;
  readonly typeDurSec: number;
  readonly outputs: readonly {
    readonly text: string;
    readonly color: string;
    readonly delaySec: number;
  }[];
};

const COMMANDS: readonly TerminalCommand[] = [
  {
    prompt: "$",
    command: "openassembler",
    startSec: 0.25,
    typeDurSec: 0.45,
    outputs: [
      {
        text: "OpenAssembler v0.4.0  |  SM80 Native Backend  |  Target: A100",
        color: COLORS.cyan,
        delaySec: 0.55,
      },
    ],
  },
  {
    prompt: "oa>",
    command: "inspect ./my-ml-repo --preflight",
    startSec: 1.15,
    typeDurSec: 0.75,
    outputs: [
      {
        text: "✓ Static discovery + CPU FX preflight: 0 blockers, native model ready",
        color: COLORS.emeraldBright,
        delaySec: 0.85,
      },
    ],
  },
  {
    prompt: "oa>",
    command: "compile ./my-ml-repo --backend modal --verify",
    startSec: 2.35,
    typeDurSec: 0.9,
    outputs: [
      {
        text: "├─ torch FX graph capture & differentiation → OA native kernels",
        color: COLORS.textMuted,
        delaySec: 1.0,
      },
      {
        text: "├─ SM80 instruction selection, register alloc & SASS encoding",
        color: COLORS.textMuted,
        delaySec: 1.25,
      },
      {
        text: "└─ ✓ Saved cubins, SASS listings & graph plan (verified vs CPU ref)",
        color: COLORS.emeraldBright,
        delaySec: 1.5,
      },
    ],
  },
  {
    prompt: "oa>",
    command: "run ./my-ml-repo --backend modal --verify-application",
    startSec: 4.15,
    typeDurSec: 0.85,
    outputs: [
      {
        text: "✓ A100 execution passed — CUDA graph replay bit-exact",
        color: COLORS.emeraldBright,
        delaySec: 1.0,
      },
    ],
  },
];

const CommandBlock: React.FC<{ readonly item: TerminalCommand }> = ({
  item,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const startFrame = item.startSec * fps;
  if (frame < startFrame) {
    return null;
  }

  const typedChars = Math.floor(
    interpolate(
      frame,
      [startFrame, startFrame + item.typeDurSec * fps],
      [0, item.command.length],
      { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
    ),
  );
  const isTyping = typedChars < item.command.length;
  const showCursor = isTyping && Math.floor(frame / 6) % 2 === 0;

  return (
    <div style={{ marginBottom: 20 }}>
      <div
        style={{
          fontFamily: monoFont,
          fontSize: 28,
          lineHeight: 1.45,
          display: "flex",
          gap: 14,
          alignItems: "center",
        }}
      >
        <span style={{ color: COLORS.emeraldBright, fontWeight: 700 }}>
          {item.prompt}
        </span>
        <span style={{ color: COLORS.text }}>
          {item.command.slice(0, typedChars)}
          {showCursor ? (
            <span
              style={{
                display: "inline-block",
                width: 14,
                height: 28,
                backgroundColor: COLORS.emeraldBright,
                marginLeft: 4,
                verticalAlign: "text-bottom",
              }}
            />
          ) : null}
        </span>
      </div>

      {item.outputs.map((out, idx) => {
        const outStart = startFrame + out.delaySec * fps;
        const opacity = interpolate(frame, [outStart, outStart + 8], [0, 1], {
          extrapolateLeft: "clamp",
          extrapolateRight: "clamp",
        });
        if (frame < outStart) {
          return null;
        }
        return (
          <div
            key={idx}
            style={{
              opacity,
              fontFamily: monoFont,
              fontSize: 24,
              lineHeight: 1.48,
              color: out.color,
              paddingLeft: 44,
              marginTop: 4,
            }}
          >
            {out.text}
          </div>
        );
      })}
    </div>
  );
};

export const CliWorkflowScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const headerOpacity = interpolate(frame, [0, 0.4 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const cardScale = interpolate(frame, [0, 0.5 * fps], [0.96, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.bezier(0.16, 1, 0.3, 1),
  });

  return (
    <AbsoluteFill>
      <Backdrop accentColor={COLORS.cyan} />
      <AbsoluteFill
        style={{
          padding: "84px 110px",
          justifyContent: "space-between",
        }}
      >
        <div style={{ opacity: headerOpacity }}>
          <div
            style={{
              fontFamily: monoFont,
              fontSize: 22,
              fontWeight: 600,
              color: COLORS.cyan,
              letterSpacing: "0.1em",
              marginBottom: 10,
            }}
          >
            01 · ZERO-CONFIG ML REPO WORKFLOW
          </div>
          <h2
            style={{
              margin: 0,
              fontFamily: displayFont,
              fontSize: 64,
              fontWeight: 700,
              color: COLORS.text,
              letterSpacing: "-0.02em",
            }}
          >
            Inspect, compile, and verify in three commands
          </h2>
        </div>

        <div
          style={{
            scale: cardScale,
            flex: 1,
            marginTop: 34,
            borderRadius: 24,
            backgroundColor: COLORS.terminalBg,
            border: `1px solid ${COLORS.cardBorder}`,
            boxShadow: "0 30px 90px rgba(0, 0, 0, 0.65)",
            overflow: "hidden",
            display: "flex",
            flexDirection: "column",
          }}
        >
          <div
            style={{
              height: 54,
              backgroundColor: COLORS.terminalHeader,
              borderBottom: `1px solid ${COLORS.cardBorder}`,
              padding: "0 24px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
            }}
          >
            <div style={{ display: "flex", gap: 10 }}>
              <div
                style={{
                  width: 14,
                  height: 14,
                  borderRadius: "50%",
                  backgroundColor: "#EF4444",
                }}
              />
              <div
                style={{
                  width: 14,
                  height: 14,
                  borderRadius: "50%",
                  backgroundColor: "#F59E0B",
                }}
              />
              <div
                style={{
                  width: 14,
                  height: 14,
                  borderRadius: "50%",
                  backgroundColor: "#10B981",
                }}
              />
            </div>
            <div
              style={{
                fontFamily: monoFont,
                fontSize: 18,
                color: COLORS.textMuted,
              }}
            >
              openassembler — ~/my-ml-repo (backend: modal A100)
            </div>
            <div
              style={{
                fontFamily: sansFont,
                fontSize: 16,
                color: COLORS.emeraldBright,
                fontWeight: 600,
              }}
            >
              cnr = compile + run
            </div>
          </div>

          <div style={{ padding: "36px 42px", flex: 1 }}>
            {COMMANDS.map((cmd) => (
              <CommandBlock key={cmd.command} item={cmd} />
            ))}
          </div>
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
