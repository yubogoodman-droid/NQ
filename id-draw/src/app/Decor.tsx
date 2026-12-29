export function Snow() {
  const flakes = Array.from({ length: 30 }, (_, i) => ({
    left: `${(i * 13) % 100}%`,
    delay: `${(i % 9) * 0.4}s`,
    duration: `${8 + (i % 6)}s`,
    kind: i % 3 === 0 ? "spark" : "blossom",
  }));

  return (
    <div className="snow" aria-hidden="true">
      {flakes.map((flake, i) => (
        <span
          key={i}
          className={`flake ${flake.kind}`}
          style={{
            left: flake.left,
            animationDelay: flake.delay,
            animationDuration: flake.duration,
          }}
        />
      ))}
    </div>
  );
}

export function MapleLeaf({ size = 42 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden="true">
      <path
        d="M32 4l4 12 10-6-3 11 12 2-9 8 8 8-12 1 3 12-11-6-2 14-2-14-11 6 3-12-12-1 8-8-9-8 12-2-3-11 10 6z"
        fill="#ff5a4a"
        stroke="#c4332c"
        strokeWidth="2"
      />
      <path d="M32 18v34" stroke="#c4332c" strokeWidth="2" />
    </svg>
  );
}

export function BlossomTree() {
  return (
    <svg width="78" height="92" viewBox="0 0 78 92" aria-hidden="true">
      <rect x="35" y="58" width="8" height="28" rx="3" fill="#8a5428" />
      <circle cx="28" cy="40" r="18" fill="#ffb7d4" />
      <circle cx="50" cy="36" r="20" fill="#ffc7de" />
      <circle cx="40" cy="24" r="16" fill="#ffd6e8" />
      <circle cx="22" cy="30" r="5" fill="#fff" />
      <circle cx="54" cy="28" r="4" fill="#fff" />
      <circle cx="40" cy="42" r="4.5" fill="#fff" />
    </svg>
  );
}

export function PinkBlob() {
  return (
    <svg width="70" height="62" viewBox="0 0 70 62" aria-hidden="true">
      <ellipse cx="35" cy="56" rx="18" ry="4" fill="rgba(90, 40, 70, 0.14)" />
      <path
        d="M12 38c0-16 10-26 23-26s23 10 23 26c0 9-9 14-23 14S12 47 12 38z"
        fill="#ff9ec4"
        stroke="#e2457d"
        strokeWidth="2.2"
      />
      <circle cx="27" cy="34" r="2.4" fill="#5a3150" />
      <circle cx="43" cy="34" r="2.4" fill="#5a3150" />
      <path d="M29 42c3 2 9 2 12 0" stroke="#5a3150" strokeWidth="1.6" fill="none" />
      <ellipse cx="24" cy="26" rx="6" ry="3.5" fill="rgba(255,255,255,0.5)" />
    </svg>
  );
}

export function RoundBuddy() {
  return (
    <svg width="78" height="78" viewBox="0 0 78 78" aria-hidden="true">
      <ellipse cx="39" cy="70" rx="18" ry="4" fill="rgba(90, 40, 70, 0.14)" />
      <circle cx="39" cy="40" r="24" fill="#fff7ea" stroke="#e2b07a" strokeWidth="2.2" />
      <circle cx="31" cy="38" r="2.5" fill="#5a3150" />
      <circle cx="47" cy="38" r="2.5" fill="#5a3150" />
      <path d="M33 48c3 3 9 3 12 0" stroke="#5a3150" strokeWidth="1.7" fill="none" />
      <ellipse cx="28" cy="30" rx="6" ry="3.5" fill="rgba(255,255,255,0.7)" />
      <path d="M22 22c5-12 25-12 30 0" fill="#e2454a" stroke="#b83232" strokeWidth="2" />
      <circle cx="39" cy="12" r="4.5" fill="#fff" />
      <rect x="24" y="20" width="30" height="6" rx="3" fill="#fff" />
    </svg>
  );
}

export function SkyBird() {
  return (
    <svg width="68" height="58" viewBox="0 0 68 58" aria-hidden="true">
      <ellipse cx="34" cy="52" rx="16" ry="4" fill="rgba(90, 40, 70, 0.14)" />
      <ellipse cx="34" cy="32" rx="20" ry="16" fill="#7ad7f0" stroke="#2f8eaa" strokeWidth="2.2" />
      <circle cx="27" cy="30" r="2.3" fill="#1d3b4a" />
      <circle cx="40" cy="30" r="2.3" fill="#1d3b4a" />
      <path d="M30 37c2 2 7 2 9 0" stroke="#1d3b4a" strokeWidth="1.5" fill="none" />
      <path d="M48 28l10-4-8 8z" fill="#ffb347" stroke="#d4891a" strokeWidth="1.4" />
      <ellipse cx="24" cy="24" rx="5" ry="3" fill="rgba(255,255,255,0.5)" />
    </svg>
  );
}
