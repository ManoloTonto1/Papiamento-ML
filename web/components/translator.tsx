"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { getHealth, translate, type Health, type TranslateSource, type Translation } from "@/lib/api";
import { DEBOUNCE_MS, HEALTH_POLL_MS, SOURCE_OPTIONS } from "@/lib/translate-constants";
import { FeedbackForm } from "./feedback-form";
import { Container } from "./container";
import { Button } from "./ui/button";
import { Label, Select, Textarea } from "./ui/field";

type Outcome = { id: number; text: string; result: Translation; seconds: number };
const LOADING_NOTICE = {
  loading: "The models are still loading. The first start downloads about 5 GB. Translation unlocks when they are ready; the review pages already work.",
  error: "The models failed to load. Check the translator container logs.",
} as const;

export function Translator() {
  const [text, setText] = useState("");
  const [source, setSource] = useState<TranslateSource>("auto");
  const [health, setHealth] = useState<Health | null>(null);
  const [pending, setPending] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const textRef = useRef(text);
  const sourceRef = useRef(source);
  const sequence = useRef(0);
  const controller = useRef<AbortController | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const lastKey = useRef<string | null>(null);

  useEffect(() => {
    let stopped = false;
    let poll: ReturnType<typeof setTimeout> | undefined;
    const check = async () => {
      try {
        const next = await getHealth();
        if (stopped) return;
        setHealth(next);
        if (next.models === "ready") return;
      } catch {
        if (stopped) return;
      }
      poll = setTimeout(check, HEALTH_POLL_MS);
    };
    check();
    return () => {
      stopped = true;
      clearTimeout(poll);
    };
  }, []);

  const blocked = health !== null && health.models !== "ready";
  const empty = text.trim() === "";
  const disabledReason = blocked ? "The models are still loading" : empty ? "Type a sentence first" : undefined;

  const run = useCallback(async (force: boolean) => {
    const input = textRef.current.trim();
    const language = sourceRef.current;
    if (input === "") return;
    const key = `${language}|${input}`;
    if (!force && key === lastKey.current) return;
    controller.current?.abort();
    const current = new AbortController();
    controller.current = current;
    const id = ++sequence.current;
    lastKey.current = key;
    const started = performance.now();
    setPending(true);
    setFailure(null);
    try {
      const result = await translate(input, language, current.signal);
      if (id !== sequence.current) return;
      setOutcome({ id, text: input, result, seconds: (performance.now() - started) / 1000 });
      setPending(false);
    } catch (error) {
      if (id !== sequence.current) return;
      lastKey.current = null;
      setFailure(error instanceof Error ? error.message : "Translation failed");
      setPending(false);
    }
  }, []);

  useEffect(() => {
    if (!blocked) run(false);
  }, [blocked, run]);

  useEffect(
    () => () => {
      clearTimeout(timer.current);
      controller.current?.abort();
    },
    [],
  );

  const handleTextChange = (event: React.ChangeEvent<HTMLTextAreaElement>) => {
    const value = event.target.value;
    setText(value);
    textRef.current = value;
    clearTimeout(timer.current);
    if (value.trim() === "") {
      controller.current?.abort();
      sequence.current += 1;
      lastKey.current = null;
      setPending(false);
      setFailure(null);
      setOutcome(null);
      return;
    }
    if (blocked) return;
    timer.current = setTimeout(() => run(false), DEBOUNCE_MS);
  };

  const handleSourceChange = (event: React.ChangeEvent<HTMLSelectElement>) => {
    const next = SOURCE_OPTIONS.find((option) => option.value === event.target.value);
    if (!next) return;
    setSource(next.value);
    sourceRef.current = next.value;
    clearTimeout(timer.current);
    if (!blocked) run(false);
  };

  const handleRetry = () => {
    if (pending || blocked || empty) return;
    clearTimeout(timer.current);
    run(true);
  };

  const notice = health && health.models !== "ready" ? LOADING_NOTICE[health.models] : null;

  return (
    <>
      <section className="bg-grape text-grape-foreground">
        <Container className="pb-12 pt-14 md:pb-16 md:pt-20">
          <h1 className="font-display text-display uppercase">Say it in Aruban Papiamento</h1>
          <p className="mt-5 max-w-xl text-statement text-grape-muted">English to Papiamento and back, in Aruban spelling. Machine translation can be wrong, so rate what you read.</p>
          {notice && (
            <p role="status" className="mt-8 max-w-3xl rounded-2xl border border-grape-muted/40 px-5 py-4 text-grape-foreground">
              {notice}
            </p>
          )}
          <div className="mt-10 flex flex-wrap items-end gap-4">
            <div>
              <Label htmlFor="source" className="text-grape-muted">
                Language
              </Label>
              <Select id="source" value={source} onChange={handleSourceChange}>
                {SOURCE_OPTIONS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </Select>
            </div>
            <span title={disabledReason}>
              <Button variant="onGrape" size="lg" disabled={pending || blocked || empty} onClick={handleRetry}>
                Translate
              </Button>
            </span>
          </div>
          <div className="mt-6 grid gap-4 md:grid-cols-2">
            <div className="text-foreground">
              <Label htmlFor="input" className="text-grape-muted">
                Your text
              </Label>
              <Textarea
                id="input"
                value={text}
                rows={8}
                className="min-h-56 rounded-3xl p-5 text-lg"
                placeholder="Type English or Papiamento"
                onChange={handleTextChange}
              />
            </div>
            <div>
              <p id="output-label" className="mb-1.5 text-sm text-grape-muted">
                Translation
              </p>
              <div
                aria-labelledby="output-label"
                aria-live="polite"
                aria-busy={pending}
                className="relative min-h-56 overflow-hidden whitespace-pre-wrap rounded-3xl bg-background p-5 text-lg text-foreground"
              >
                {pending && <span aria-hidden className="pending-sweep absolute inset-x-0 top-0 h-0.5 bg-grape" />}
                {failure && !pending && <span role="alert" className="text-destructive">{failure}</span>}
                {!failure && outcome && <span className={pending ? "opacity-50 transition-opacity" : "transition-opacity"}>{outcome.result.translation}</span>}
                {!failure && !outcome && !pending && <span className="text-muted-foreground">The translation appears here.</span>}
                {!failure && !outcome && pending && <span className="text-muted-foreground">Translating…</span>}
              </div>
              {outcome && (
                <p role="status" className="mt-2 text-sm text-grape-muted">
                  {pending ? "Translating…" : outcome && `${outcome.result.src} → ${outcome.result.tgt} · ${outcome.seconds.toFixed(1)} s`}
                </p>
              )}
            </div>
          </div>
        </Container>
      </section>
      {outcome && (
        <Container>
          <FeedbackForm key={outcome.id} input={outcome.text} result={outcome.result} disabled={pending} />
        </Container>
      )}
    </>
  );
}
