export function Snow() {
  const flakes = Array.from({ length: 32 }, (_, i) => ({
    left: `${(i * 13) % 100}%`,
    delay: `${(i % 9) * 0.4}s`,
    duration: `${7 + (i % 6)}s`,
    size: `${10 + (i % 5) * 3}px`,
    char: i % 5 === 0 ? "🍁" : i % 4 === 0 ? "❄" : i % 4 === 1 ? "❅" : "•",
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

export function OrangeMushroom() {
  return (
    <svg width="92" height="92" viewBox="0 0 92 92" aria-hidden="true">
      <ellipse cx="46" cy="84" rx="22" ry="5" fill="rgba(60,40,20,0.18)" />
      <ellipse cx="46" cy="62" rx="16" ry="18" fill="#f4d7a8" stroke="#8a5428" strokeWidth="2.4" />
      <circle cx="39" cy="60" r="2.4" fill="#2b1a10" />
      <circle cx="53" cy="60" r="2.4" fill="#2b1a10" />
      <path d="M40 68c3 3 9 3 12 0" stroke="#2b1a10" strokeWidth="1.8" fill="none" />
      <path d="M14 54c3-26 61-26 64 0-10 9-54 9-64 0z" fill="#f08a1a" stroke="#b85a10" strokeWidth="2.4" />
      <circle cx="30" cy="40" r="6" fill="#fff6de" />
      <circle cx="48" cy="34" r="7.5" fill="#fff6de" />
      <circle cx="64" cy="42" r="5" fill="#fff6de" />
      <path d="M28 18h36l-5 10H33z" fill="#d23b2c" stroke="#8a2418" strokeWidth="2" />
      <circle cx="46" cy="15" r="5" fill="#fff" />
      <rect x="40" y="8" width="12" height="6" rx="2" fill="#1f7a45" />
    </svg>
  );
}

export function GreenSlime() {
  return (
    <svg width="64" height="52" viewBox="0 0 64 52" aria-hidden="true">
      <ellipse cx="32" cy="46" rx="18" ry="4" fill="rgba(60,40,20,0.16)" />
      <path
        d="M10 34c0-16 10-26 22-26s22 10 22 26c0 8-8 12-22 12S10 42 10 34z"
        fill="#6fd36a"
        stroke="#2f8a3a"
        strokeWidth="2.2"
      />
      <circle cx="24" cy="30" r="2.3" fill="#1d3b22" />
      <circle cx="40" cy="30" r="2.3" fill="#1d3b22" />
      <path d="M26 37c3 2 9 2 12 0" stroke="#1d3b22" strokeWidth="1.6" fill="none" />
      <ellipse cx="22" cy="22" rx="5" ry="3" fill="rgba(255,255,255,0.45)" />
    </svg>
  );
}

export function BlueSnail() {
  return (
    <svg width="70" height="52" viewBox="0 0 70 52" aria-hidden="true">
      <ellipse cx="34" cy="46" rx="20" ry="4" fill="rgba(60,40,20,0.16)" />
      <path d="M12 36c8 8 28 8 40 0 4-3 6-8 4-12" fill="#7ec8f0" stroke="#2f6f9a" strokeWidth="2.2" />
      <circle cx="40" cy="24" r="14" fill="#4aa3d8" stroke="#2f6f9a" strokeWidth="2.2" />
      <circle cx="40" cy="24" r="7" fill="#d7f1ff" stroke="#2f6f9a" strokeWidth="1.6" />
      <circle cx="18" cy="30" r="2" fill="#1d3b22" />
      <path d="M14 22c-2-6 2-10 4-8" stroke="#2f6f9a" strokeWidth="2" fill="none" />
      <path d="M20 20c0-7 4-10 6-8" stroke="#2f6f9a" strokeWidth="2" fill="none" />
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
