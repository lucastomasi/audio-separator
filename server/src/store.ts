export type Subscriber = {
  id: string;
  email: string;
  status: string;
  payer_id: string | null;
  current_period_end: number | null;
  last_payment_id: string | null;
  license_key: string | null;
  created_at: number;
  updated_at: number;
};

export interface Store {
  getSubscriber(id: string): Promise<Subscriber | null>;
  getSubscriberByEmail(email: string): Promise<Subscriber | null>;
  listSubscribers(): Promise<Subscriber[]>;
  upsertSubscriber(row: Subscriber): Promise<void>;
  seenEvent(id: string): Promise<boolean>;
  rememberEvent(id: string, at: number): Promise<void>;
  hitRateLimit(key: string, limit: number, windowSeconds: number, now: number): Promise<boolean>;
}

export class MemoryStore implements Store {
  subscribers = new Map<string, Subscriber>();
  events = new Set<string>();
  rates = new Map<string, { window_start: number; count: number }>();

  async getSubscriber(id: string): Promise<Subscriber | null> {
    return this.subscribers.get(id) ?? null;
  }

  async getSubscriberByEmail(email: string): Promise<Subscriber | null> {
    const needle = email.trim().toLowerCase();
    let best: Subscriber | null = null;
    for (const row of this.subscribers.values()) {
      if (row.email === needle && (!best || row.updated_at > best.updated_at)) best = row;
    }
    return best;
  }

  async listSubscribers(): Promise<Subscriber[]> {
    return [...this.subscribers.values()].sort((a, b) => b.updated_at - a.updated_at);
  }

  async upsertSubscriber(row: Subscriber): Promise<void> {
    this.subscribers.set(row.id, { ...row, email: row.email.trim().toLowerCase() });
  }

  async seenEvent(id: string): Promise<boolean> {
    return this.events.has(id);
  }

  async rememberEvent(id: string, _at: number): Promise<void> {
    this.events.add(id);
  }

  async hitRateLimit(
    key: string,
    limit: number,
    windowSeconds: number,
    now: number,
  ): Promise<boolean> {
    const current = this.rates.get(key);
    if (!current || now - current.window_start >= windowSeconds) {
      this.rates.set(key, { window_start: now, count: 1 });
      return false;
    }
    current.count += 1;
    return current.count > limit;
  }
}

type D1Like = {
  prepare(query: string): {
    bind(...values: unknown[]): {
      first<T>(): Promise<T | null>;
      all<T>(): Promise<{ results: T[] }>;
      run(): Promise<unknown>;
    };
    first<T>(): Promise<T | null>;
    all<T>(): Promise<{ results: T[] }>;
    run(): Promise<unknown>;
  };
};

export class D1Store implements Store {
  db: D1Like;

  constructor(db: D1Like) {
    this.db = db;
  }

  async getSubscriber(id: string): Promise<Subscriber | null> {
    return (
      (await this.db.prepare("SELECT * FROM subscribers WHERE id = ?").bind(id).first<Subscriber>()) ??
      null
    );
  }

  async getSubscriberByEmail(email: string): Promise<Subscriber | null> {
    return (
      (await this.db
        .prepare("SELECT * FROM subscribers WHERE email = ? ORDER BY updated_at DESC LIMIT 1")
        .bind(email.trim().toLowerCase())
        .first<Subscriber>()) ?? null
    );
  }

  async listSubscribers(): Promise<Subscriber[]> {
    const result = await this.db
      .prepare("SELECT * FROM subscribers ORDER BY updated_at DESC LIMIT 500")
      .all<Subscriber>();
    return result.results ?? [];
  }

  async upsertSubscriber(row: Subscriber): Promise<void> {
    await this.db
      .prepare(
        `INSERT INTO subscribers
          (id, email, status, payer_id, current_period_end, last_payment_id, license_key, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET
           email = excluded.email,
           status = excluded.status,
           payer_id = excluded.payer_id,
           current_period_end = excluded.current_period_end,
           last_payment_id = excluded.last_payment_id,
           license_key = excluded.license_key,
           updated_at = excluded.updated_at`,
      )
      .bind(
        row.id,
        row.email.trim().toLowerCase(),
        row.status,
        row.payer_id,
        row.current_period_end,
        row.last_payment_id,
        row.license_key,
        row.created_at,
        row.updated_at,
      )
      .run();
  }

  async seenEvent(id: string): Promise<boolean> {
    const row = await this.db
      .prepare("SELECT id FROM webhook_events WHERE id = ?")
      .bind(id)
      .first<{ id: string }>();
    return Boolean(row);
  }

  async rememberEvent(id: string, at: number): Promise<void> {
    await this.db
      .prepare("INSERT OR IGNORE INTO webhook_events (id, received_at) VALUES (?, ?)")
      .bind(id, at)
      .run();
  }

  async hitRateLimit(
    key: string,
    limit: number,
    windowSeconds: number,
    now: number,
  ): Promise<boolean> {
    const row = await this.db
      .prepare("SELECT window_start, count FROM rate_limits WHERE key = ?")
      .bind(key)
      .first<{ window_start: number; count: number }>();
    if (!row || now - row.window_start >= windowSeconds) {
      await this.db
        .prepare(
          `INSERT INTO rate_limits (key, window_start, count) VALUES (?, ?, 1)
           ON CONFLICT(key) DO UPDATE SET window_start = excluded.window_start, count = 1`,
        )
        .bind(key, now)
        .run();
      return false;
    }
    const next = row.count + 1;
    await this.db.prepare("UPDATE rate_limits SET count = ? WHERE key = ?").bind(next, key).run();
    return next > limit;
  }
}
