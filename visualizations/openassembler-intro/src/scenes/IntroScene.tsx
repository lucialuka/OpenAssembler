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

export const IntroScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const logoOpacity = interpolate(frame, [0, 0.5 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const logoScale = interpolate(frame, [0, 0.7 * fps], [0.9, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.spring({ damping: 200 }),
  });

  const badgeOpacity = interpolate(frame, [0.35 * fps, 0.85 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const badgeY = interpolate(frame, [0.35 * fps, 0.85 * fps], [18, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.bezier(0.16, 1, 0.3, 1),
  });

  const titleOpacity = interpolate(frame, [0.55 * fps, 1.15 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const titleY = interpolate(frame, [0.55 * fps, 1.15 * fps], [28, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.bezier(0.16, 1, 0.3, 1),
  });

  const subtitleOpacity = interpolate(frame, [0.95 * fps, 1.55 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const subtitleY = interpolate(frame, [0.95 * fps, 1.55 * fps], [20, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.bezier(0.16, 1, 0.3, 1),
  });

  return (
    <AbsoluteFill>
      <Backdrop />
      <AbsoluteFill
        style={{
          padding: "96px 120px",
          justifyContent: "center",
          alignItems: "center",
          textAlign: "center",
        }}
      >
        <div
          style={{
            opacity: logoOpacity,
            scale: logoScale,
            marginBottom: 28,
            padding: "16px 32px",
            borderRadius: 24,
            backgroundColor: "#03060C",
            border: `1px solid ${COLORS.cardBorder}`,
            boxShadow: `0 24px 80px ${COLORS.emerald}22`,
          }}
        >
          <Img
            src={staticFile("openassembler_logo.png")}
            style={{
              height: 150,
              width: "auto",
              objectFit: "contain",
              display: "block",
              mixBlendMode: "lighten",
            }}
          />
        </div>

        <div
          style={{
            opacity: badgeOpacity,
            translate: `0px ${badgeY}px`,
            fontFamily: monoFont,
            fontSize: 22,
            fontWeight: 600,
            letterSpacing: "0.14em",
            color: COLORS.emeraldBright,
            backgroundColor: "rgba(16, 185, 129, 0.12)",
            border: `1px solid ${COLORS.emerald}4D`,
            padding: "10px 24px",
            borderRadius: 999,
            marginBottom: 28,
          }}
        >
          SM80 · NATIVE NVIDIA SASS · A100 CLI
        </div>

        <h1
          style={{
            margin: 0,
            opacity: titleOpacity,
            translate: `0px ${titleY}px`,
            fontFamily: displayFont,
            fontSize: 102,
            fontWeight: 700,
            lineHeight: 1.05,
            letterSpacing: "-0.03em",
            color: COLORS.text,
          }}
        >
          OpenAssembler CLI
        </h1>

        <p
          style={{
            margin: "26px 0 0 0",
            maxWidth: 1220,
            opacity: subtitleOpacity,
            translate: `0px ${subtitleY}px`,
            fontFamily: sansFont,
            fontSize: 38,
            fontWeight: 500,
            lineHeight: 1.38,
            color: COLORS.textMuted,
          }}
        >
          Compile PyTorch ML repositories straight to{" "}
          <span style={{ color: COLORS.text }}>native A100 cubins</span> —
          without Triton or Inductor fallback.
        </p>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
