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

type BenchmarkCase = {
  readonly label: string;
  readonly mode: "Train" | "Infer";
  readonly oaUs: number;
  readonly inductorUs: number;
  readonly speedup: string;
  readonly delaySec: number;
};

// Measured on Modal A100-40GB in exp/triton_parity/RESULTS.md (final2-20261202T113816Z).
const BENCHMARKS: readonly BenchmarkCase[] = [
  {
    label: "residual_regression-small",
    mode: "Train",
    oaUs: 256,
    inductorUs: 1281,
    speedup: "4.99×",
    delaySec: 0.25,
  },
  {
    label: "gated_forecaster-small",
    mode: "Train",
    oaUs: 337,
    inductorUs: 1531,
    speedup: "4.55×",
    delaySec: 0.55,
  },
  {
    label: "cnn_energy-small",
    mode: "Infer",
    oaUs: 85,
    inductorUs: 382,
    speedup: "4.52×",
    delaySec: 0.85,
  },
  {
    label: "geometric_attention-small",
    mode: "Train",
    oaUs: 327,
    inductorUs: 1238,
    speedup: "3.79×",
    delaySec: 1.15,
  },
  {
    label: "causal_decoder-small",
    mode: "Infer",
    oaUs: 124,
    inductorUs: 385,
    speedup: "3.10×",
    delaySec: 1.45,
  },
];

const BenchmarkRow: React.FC<{ readonly item: BenchmarkCase }> = ({ item }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const start = item.delaySec * fps;

  const rowOpacity = interpolate(frame, [start, start + 0.35 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const barProgress = interpolate(
    frame,
    [start + 0.1 * fps, start + 0.85 * fps],
    [0, 1],
    {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
      easing: Easing.bezier(0.16, 1, 0.3, 1),
    },
  );
  const badgeScale = interpolate(
    frame,
    [start + 0.45 * fps, start + 0.9 * fps],
    [0.7, 1],
    {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
      easing: Easing.spring({ damping: 180 }),
    },
  );

  // Normalize each row against Inductor/Triton (100% baseline bar) so latency reduction is obvious.
  const oaPct = (item.oaUs / item.inductorUs) * 100;

  return (
    <div
      style={{
        opacity: rowOpacity,
        display: "grid",
        gridTemplateColumns: "450px 1fr 160px",
        alignItems: "center",
        gap: 28,
        padding: "18px 26px",
        borderRadius: 18,
        backgroundColor: COLORS.card,
        border: `1px solid ${COLORS.cardBorder}`,
      }}
    >
      <div>
        <div
          style={{
            fontFamily: monoFont,
            fontSize: 23,
            fontWeight: 600,
            color: COLORS.text,
          }}
        >
          {item.label}
        </div>
        <div
          style={{
            fontFamily: sansFont,
            fontSize: 18,
            color: COLORS.textMuted,
            marginTop: 4,
          }}
        >
          {item.mode} · step latency (µs, lower is better)
        </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
          <div
            style={{
              height: 18,
              width: `${Math.max(4, oaPct * barProgress)}%`,
              borderRadius: 999,
              background: `linear-gradient(90deg, ${COLORS.emerald} 0%, ${COLORS.emeraldBright} 100%)`,
              boxShadow: `0 0 18px ${COLORS.emerald}55`,
            }}
          />
          <span
            style={{
              fontFamily: monoFont,
              fontSize: 20,
              fontWeight: 700,
              color: COLORS.emeraldBright,
            }}
          >
            OA {item.oaUs} µs
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
          <div
            style={{
              height: 14,
              width: `${78 * barProgress}%`,
              borderRadius: 999,
              backgroundColor: COLORS.slateBar,
            }}
          />
          <span
            style={{
              fontFamily: monoFont,
              fontSize: 18,
              color: COLORS.textMuted,
            }}
          >
            Inductor {item.inductorUs} µs
          </span>
        </div>
      </div>

      <div
        style={{
          scale: badgeScale,
          textAlign: "center",
          fontFamily: displayFont,
          fontSize: 34,
          fontWeight: 700,
          color: COLORS.emeraldBright,
          backgroundColor: "rgba(16, 185, 129, 0.14)",
          border: `1px solid ${COLORS.emerald}66`,
          borderRadius: 14,
          padding: "10px 0",
        }}
      >
        {item.speedup}
      </div>
    </div>
  );
};

export const SpeedupsScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const headerOpacity = interpolate(frame, [0, 0.4 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const summaryOpacity = interpolate(frame, [1.8 * fps, 2.3 * fps], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <AbsoluteFill>
      <Backdrop />
      <AbsoluteFill
        style={{
          padding: "76px 110px",
          justifyContent: "space-between",
        }}
      >
        <div
          style={{
            opacity: headerOpacity,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "flex-end",
            gap: 28,
          }}
        >
          <div>
            <div
              style={{
                fontFamily: monoFont,
                fontSize: 21,
                fontWeight: 600,
                color: COLORS.emeraldBright,
                letterSpacing: "0.1em",
                marginBottom: 8,
              }}
            >
              03 · REAL A100-40GB BENCHMARKS VS TORCHINDUCTOR / TRITON
            </div>
            <h2
              style={{
                margin: 0,
                fontFamily: displayFont,
                fontSize: 52,
                fontWeight: 700,
                color: COLORS.text,
                letterSpacing: "-0.02em",
                whiteSpace: "nowrap",
              }}
            >
              Faster in 19 of 20 measured cases (1.3–5.0×)
            </h2>
          </div>

          <div
            style={{
              opacity: summaryOpacity,
              fontFamily: monoFont,
              fontSize: 20,
              color: COLORS.cyan,
              backgroundColor: "rgba(56, 189, 248, 0.12)",
              border: `1px solid ${COLORS.cyan}4D`,
              padding: "10px 20px",
              borderRadius: 12,
              whiteSpace: "nowrap",
              flexShrink: 0,
            }}
          >
            Modal A100-40GB · Bit-exact graph replay
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          {BENCHMARKS.map((item) => (
            <BenchmarkRow key={`${item.label}-${item.mode}`} item={item} />
          ))}
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
