"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useCallback, useEffect, useState } from "react";

import { getReviewSet, saveReviewAnswer, type ReviewAnswer, type ReviewItem, type ReviewSetDetail } from "@/lib/api";
import { useRemote } from "@/lib/use-remote";
import { Container } from "./container";
import { ProgressBar } from "./progress-bar";
import { hintFor, initialAnswer, ReviewItemForm } from "./review-item-form";
import { Button } from "./ui/button";

const POSITION_PARAM = "i";

function firstOpenIndex(items: ReviewItem[]) {
  const index = items.findIndex((item) => !item.done);
  return index < 0 ? 0 : index;
}

function nextOpenIndex(items: ReviewItem[], from: number) {
  const after = items.findIndex((item, index) => index > from && !item.done);
  return after >= 0 ? after : items.findIndex((item, index) => index < from && !item.done);
}

function parsePosition(value: string | null, count: number) {
  const parsed = Number.parseInt(value ?? "", 10);
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > count) return null;
  return parsed - 1;
}

export function ReviewSession({ setKey }: { setKey: string }) {
  const load = useCallback(() => getReviewSet(setKey), [setKey]);
  const { data, error } = useRemote(load);

  if (error) {
    return (
      <Container className="pt-16">
        <p role="alert" className="text-destructive">Could not load this review set: {error}</p>
        <Link href="/review" className="mt-4 inline-block underline">Back to all sets</Link>
      </Container>
    );
  }
  if (!data) {
    return (
      <Container className="pt-16">
        <p className="text-muted-foreground" role="status">Loading the review set</p>
      </Container>
    );
  }
  return <ReviewWorkspace initial={data} />;
}

function ReviewWorkspace({ initial }: { initial: ReviewSetDetail }) {
  const router = useRouter();
  const params = useSearchParams();
  const [items, setItems] = useState(initial.items);
  const [answers, setAnswers] = useState<Record<string, ReviewAnswer>>({});
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState<{ kind: "info" | "error"; text: string } | null>(null);

  const position = parsePosition(params.get(POSITION_PARAM), items.length) ?? firstOpenIndex(items);
  const item = items[position];
  const done = items.filter((entry) => entry.done).length;
  const set = { ...initial, items };

  const goTo = useCallback(
    (index: number) => {
      if (index < 0 || index >= items.length) return;
      setMessage(null);
      router.replace(`?${POSITION_PARAM}=${index + 1}`, { scroll: false });
    },
    [items.length, router],
  );

  useEffect(() => {
    if (parsePosition(params.get(POSITION_PARAM), items.length) === null && items.length > 0) {
      router.replace(`?${POSITION_PARAM}=${position + 1}`, { scroll: false });
    }
  }, [params, items.length, position, router]);

  const answer = item ? (answers[item.id] ?? initialAnswer(set, item)) : {};
  const missingRequired = initial.required !== null && !answer[initial.required]?.trim();
  const nextOpen = nextOpenIndex(items, position);
  const requiredLabel = initial.required ? (initial.labels[initial.required] ?? initial.required) : "";
  const saveBlocker = missingRequired ? `Answer "${requiredLabel}" first` : undefined;

  const handleSave = useCallback(async () => {
    if (!item || saving || missingRequired) return;
    setSaving(true);
    setMessage(null);
    try {
      await saveReviewAnswer(initial.key, item.rid, answer);
      setItems((current) => current.map((entry) => (entry.id === item.id ? { ...entry, answer, done: true } : entry)));
      if (position < items.length - 1) goTo(position + 1);
      else setMessage({ kind: "info", text: "Saved. That was the last item." });
    } catch (failure) {
      setMessage({ kind: "error", text: failure instanceof Error ? failure.message : "Could not save" });
    } finally {
      setSaving(false);
    }
  }, [item, saving, missingRequired, initial.key, answer, position, items.length, goTo]);

  const handleAnswer = (next: ReviewAnswer) => {
    if (!item) return;
    setAnswers((current) => ({ ...current, [item.id]: next }));
  };

  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        handleSave();
      }
      if (event.altKey && event.key === "ArrowLeft") goTo(position - 1);
      if (event.altKey && event.key === "ArrowRight") goTo(position + 1);
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [handleSave, goTo, position]);

  if (!item) {
    return (
      <Container className="pt-16">
        <h1 className="text-title">{initial.title}</h1>
        <p className="mt-4 text-muted-foreground">This set has no items.</p>
        <Link href="/review" className="mt-4 inline-block underline">Back to all sets</Link>
      </Container>
    );
  }

  const hint = hintFor(initial);

  return (
    <Container className="pt-10 md:pt-14">
      <Link href="/review" className="text-sm text-muted-foreground underline-offset-4 hover:text-foreground hover:underline">
        All review sets
      </Link>
      <div className="mt-4 grid gap-4 md:grid-cols-[minmax(0,1fr)_18rem] md:items-end md:gap-12">
        <h1 className="text-title">{initial.title}</h1>
        <div>
          <p className="mb-2 text-sm text-muted-foreground">{done} / {items.length} done</p>
          <ProgressBar done={done} total={items.length} label={`${initial.title} progress`} />
        </div>
      </div>
      <article className="mt-10 max-w-3xl" aria-labelledby="item-heading">
        <div className="mb-6 flex flex-wrap items-center gap-x-4 gap-y-1">
          <h2 id="item-heading" className="text-xl">
            Item {position + 1} of {items.length}
          </h2>
          <p className="text-sm text-muted-foreground">{item.rid}</p>
          <p className={item.done ? "text-sm text-foreground" : "text-sm text-muted-foreground"}>{item.done ? "Done" : "Open"}</p>
        </div>
        {hint && <p className="mb-6 text-muted-foreground">{hint}</p>}
        <ReviewItemForm key={item.id} set={set} item={item} formId={`item-${position}`} answer={answer} onChange={handleAnswer} />
        <div className="mt-8 flex flex-wrap items-center gap-3">
          <span title={saveBlocker}>
            <Button size="lg" disabled={saving || missingRequired} onClick={handleSave}>
              {saving ? "Saving" : "Save & next"}
            </Button>
          </span>
          <Button variant="outline" disabled={position === 0} title={position === 0 ? "This is the first item" : undefined} onClick={() => goTo(position - 1)}>
            Previous
          </Button>
          <Button variant="outline" disabled={position === items.length - 1} title={position === items.length - 1 ? "This is the last item" : undefined} onClick={() => goTo(position + 1)}>
            Skip
          </Button>
          <Button variant="ghost" disabled={nextOpen < 0} title={nextOpen < 0 ? "No open items left" : undefined} onClick={() => goTo(nextOpen)}>
            Next open
          </Button>
        </div>
        <p role={message?.kind === "error" ? "alert" : "status"} className="mt-4 min-h-6 text-sm text-muted-foreground">
          {message?.kind === "error" ? `Not saved: ${message.text}` : message?.text}
        </p>
        <p className="mt-6 text-sm text-muted-foreground">
          Shortcuts: <kbd className="font-sans">Ctrl</kbd> + <kbd className="font-sans">Enter</kbd> save and next, <kbd className="font-sans">Alt</kbd> + arrow keys previous and next.
        </p>
      </article>
    </Container>
  );
}
