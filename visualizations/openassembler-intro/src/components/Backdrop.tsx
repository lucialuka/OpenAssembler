import React from "react";
import { AbsoluteFill, interpolate, useCurrentFrame, useVideoConfig } from "remotion";
import { COLORS } from "../theme";

type BackdropProps = {
  readonly accentColor?: string;
};

export const Backdrop: React.FC<BackdropProps> = ({
  accentColor = COLORS.emerald,
}) => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();

  const driftX = interpolate(frame, [0, durationInFrames], [0, 48], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const driftY = interpolate(frame, [0, durationInFrames], [0, 28], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.bg, overflow: "hidden" }}>
      <div
        style={{
          position: "absolute",
          inset: -120,
          backgroundImage: `linear-gradient(to right, rgba(148, 163, 184, 0.06) 1px, transparent 1px), linear-gradient(to bottom, rgba(148, 163, 184, 0.06) 1px, transparent 1px)`,
          backgroundSize: "72px 72px",
          translate: `${driftX}px ${driftY}px`,
        }}
      />
      <div
        style={{
          position: "absolute",
          top: -260,
          left: "18%",
          width: 960,
          height: 620,
          borderRadius: "50%",
          background: `radial-gradient(circle, ${accentColor}26 0%, transparent 70%)`,
          filter: "blur(30px)",
        }}
      />
      <div
        style={{
          position: "absolute",
          bottom: -280,
          right: "10%",
          width: 820,
          height: 540,
          borderRadius: "50%",
          background: `radial-gradient(circle, ${COLORS.cyan}1E 0%, transparent 72%)`,
          filter: "blur(30px)",
        }}
      />
    </AbsoluteFill>
  );
};
