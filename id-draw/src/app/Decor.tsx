export function Snow() {
  const flakes = Array.from({ length: 28 }, (_, i) => ({
    left: `${(i * 17) % 100}%`,
    delay: `${(i % 9) * 0.45}s`,
    duration: `${7 + (i % 6)}s`,
    size: `${10 + (i % 5) * 3}px`,
    char: i % 4 === 0 ? "❄" : i % 4 === 1 ? "❅" : "•",
  }));

  return (
    <div className="snow" aria-hidden="true">
      {flakes.map((flake, i) => (
        <span
          key={i}
          className="flake"
          style={{
            left: flake.left,
            animationDelay: flake.delay,
            animationDuration: flake.duration,
            fontSize: flake.size,
          }}
        >
          {flake.char}
        </span>
      ))}
    </div>
  );
}

export function MapleLeaf({ size = 42 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden="true">
      <path
        d="M32 4l4 12 10-6-3 11 12 2-9 8 8 8-12 1 3 12-11-6-2 14-2-14-11 6 3-12-12-1 8-8-9-8 12-2-3-11 10 6z"
        fill="#e24b2a"
        stroke="#8a2a16"
        strokeWidth="2"
      />
      <path d="M32 18v34" stroke="#8a2a16" strokeWidth="2" />
    </svg>
  );
}

export function GiftMushroom() {
  return (
    <svg width="72" height="72" viewBox="0 0 72 72" aria-hidden="true">
      <ellipse cx="36" cy="64" rx="16" ry="4" fill="rgba(60,40,20,0.18)" />
      <rect x="26" y="38" width="20" height="22" rx="8" fill="#f6e2c4" stroke="#8a5428" strokeWidth="2" />
      <circle cx="31" cy="48" r="2" fill="#3b2716" />
      <circle cx="41" cy="48" r="2" fill="#3b2716" />
      <path d="M32 54c2 2 6 2 8 0" stroke="#3b2716" strokeWidth="1.6" fill="none" />
      <path d="M12 40c2-18 46-18 48 0-8 6-40 6-48 0z" fill="#e24b2a" stroke="#8a2a16" strokeWidth="2" />
      <circle cx="24" cy="30" r="4" fill="#fff4d6" />
      <circle cx="38" cy="26" r="5" fill="#fff4d6" />
      <circle cx="50" cy="32" r="3.5" fill="#fff4d6" />
      <path d="M22 16h28l-4 8H26z" fill="#1f7a45" stroke="#145c32" strokeWidth="2" />
      <circle cx="36" cy="14" r="4" fill="#f0b429" />
    </svg>
  );
}

export function MiniTree() {
  return (
    <svg width="54" height="72" viewBox="0 0 54 72" aria-hidden="true">
      <rect x="23" y="54" width="8" height="14" rx="2" fill="#8a5428" />
      <path d="M27 6l16 22H11z" fill="#1f7a45" stroke="#145c32" strokeWidth="2" />
      <path d="M27 20l18 24H9z" fill="#2f9a55" stroke="#145c32" strokeWidth="2" />
      <circle cx="20" cy="30" r="2.2" fill="#f0b429" />
      <circle cx="33" cy="38" r="2.2" fill="#e24b2a" />
      <circle cx="24" cy="44" r="2.2" fill="#7ec8f0" />
    </svg>
  );
}
