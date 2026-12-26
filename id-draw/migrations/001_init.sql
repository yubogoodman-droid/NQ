create table if not exists participants (
  id serial primary key,
  code text not null unique,
  created_at timestamptz not null default now()
);

create table if not exists prizes (
  id serial primary key,
  name text not null,
  quantity integer not null check (quantity > 0 and quantity <= 500),
  created_at timestamptz not null default now()
);

create table if not exists draws (
  id serial primary key,
  participant_id integer not null unique references participants(id),
  prize_id integer not null references prizes(id),
  drawn_at timestamptz not null default now()
);

create index if not exists draws_prize_id_idx on draws (prize_id);
