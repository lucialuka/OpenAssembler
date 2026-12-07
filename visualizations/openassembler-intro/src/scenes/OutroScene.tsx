import React from "react";
import {
  AbsoluteFill,
  Easing,
  Img,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { Backdrop } from "../components/Backdrop";
import { displayFont, monoFont, sansFont } from "../fonts";
import { COLORS } from "../theme";

export const OutroScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const cardOpacity = interpolate(frame, [0, 0.5 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const cardScale = interpolate(frame, [0, 0.65 * fps], [0.94, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.spring({ damping: 200 }),
  });
  const cmdOpacity = interpolate(frame, [0.45 * fps, 1.0 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <AbsoluteFill>
      <Backdrop accentColor={COLORS.emeraldBright} />
      <AbsoluteFill
        style={{
          padding: "96px 120px",
          justifyContent: "center",
          alignItems: "center",
        }}
      >
        <div
          style={{
            opacity: cardOpacity,
            scale: cardScale,
            width: "100%",
            maxWidth: 1460,
            borderRadius: 32,
            backgroundColor: COLORS.card,
            border: `1.5px solid ${COLORS.emerald}55`,
            padding: "64px 72px",
            boxShadow: `0 32px 110px ${COLORS.emerald}22`,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            textAlign: "center",
          }}
        >
          <Img
            src={staticFile("openassembler_logo.png")}
            style={{
              height: 96,
              width: "auto",
              marginBottom: 24,
              mixBlendMode: "lighten",
            }}
          />

          <h2
            style={{
              margin: 0,
              fontFamily: displayFont,
              fontSize: 72,
              fontWeight: 700,
              color: COLORS.text,
              letterSpacing: "-0.025em",
            }}
          >
            Ship native A100 speedups today
          </h2>

          <p
            style={{
              margin: "18px 0 40px 0",
              fontFamily: sansFont,
              fontSize: 32,
              color: COLORS.textMuted,
            }}
          >
            Install via Homebrew and compile your PyTorch repo in one command:
          </p>

          <div
            style={{
              opacity: cmdOpacity,
              width: "100%",
              backgroundColor: COLORS.terminalBg,
              border: `1px solid ${COLORS.cardBorder}`,
              borderRadius: 20,
              padding: "30px 38px",
              textAlign: "left",
              fontFamily: monoFont,
              fontSize: 23,
              lineHeight: 1.85,
            }}
          >
            <div>
              <span style={{ color: COLORS.emeraldBright }}>$ </span>
              <span style={{ color: COLORS.text }}>
                brew tap lucialuka/openassembler https://github.com/lucialuka/OpenAssembler
              </span>
            </div>
            <div>
              <span style={{ color: COLORS.emeraldBright }}>$ </span>
              <span style={{ color: COLORS.text }}>
                brew install lucialuka/openassembler/openassembler
              </span>
            </div>
            <div>
              <span style={{ color: COLORS.cyan }}>oa&gt; </span>
              <span style={{ color: COLORS.emeraldBright, fontWeight: 700 }}>
                cnr ./your-ml-repo --backend modal --verify
              </span>
            </div>
          </div>

          <div
            style={{
              marginTop: 32,
              fontFamily: monoFont,
              fontSize: 22,
              color: COLORS.textMuted,
            }}
          >
            github.com/lucialuka/OpenAssembler · Python 3.12+ · Linux & macOS · Apache 2.0
          </div>
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
