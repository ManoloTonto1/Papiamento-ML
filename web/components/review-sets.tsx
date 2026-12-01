"use client";

import Link from "next/link";

import { getReviewSets, type ReviewSet } from "@/lib/api";
import { useRemote } from "@/lib/use-remote";
import { Container } from "./container";
import { ProgressBar } from "./progress-bar";

function status(set: ReviewSet) {
  if (set.done >= set.total) return "Review again";
  return set.done === 0 ? "Start" : "Continue";
}

export function ReviewSets() {
  const { data, error } = useRemote(getReviewSets);
  const done = data?.reduce((sum, set) => sum + set.done, 0) ?? 0;
  const total = data?.reduce((sum, set) => sum + set.total, 0) ?? 0;

  return (
    <>
      <section className="bg-grape text-grape-foreground">
        <Container className="pb-12 pt-14 md:pb-16 md:pt-20">
          <h1 className="font-display text-display uppercase">Review</h1>
          <p className="mt-5 max-w-xl text-statement text-grape-muted">
            Native-speaker checks on the test data. Every save is written to <code className="font-mono text-[0.9em]">review/answers/</code> straight away.
          </p>
          <div className="mt-10 max-w-xl" aria-live="polite">
            <p className="mb-3 text-statement">
              {data ? `${done} of ${total} answered` : error ? "Could not load progress" : "Loading progress"}
            </p>
            <ProgressBar done={done} total={total} label="Overall review progress" tone="light" />
          </div>
        </Container>
      </section>
      <Container className="mt-10 md:mt-14">
        {error && <p role="alert" className="text-destructive">Could not load the review sets: {error}</p>}
        {data && data.length === 0 && (
          <p className="max-w-xl text-muted-foreground">
            No review files found. Put them in <code className="font-mono text-[0.9em]">review/</code> and restart the translator service.
          </p>
        )}
        {data && data.length > 0 && (
          <ul className="divide-y border-y">
            {data.map((set) => (
              <li key={set.key}>
                <Link
                  href={`/review/${encodeURIComponent(set.key)}`}
                  className="group grid gap-4 py-7 transition-colors md:grid-cols-[minmax(0,1fr)_16rem_9rem] md:items-center md:gap-10"
                >
                  <span>
                    <span className="block text-xl text-foreground underline-offset-8 group-hover:underline">{set.title}</span>
                    <span className="mt-1 block text-sm text-muted-foreground">{set.minutes}</span>
                  </span>
                  <span className="block">
                    <span className="mb-2 block text-sm text-muted-foreground">
                      {set.done} / {set.total} done
                    </span>
                    <ProgressBar done={set.done} total={set.total} label={`${set.title} progress`} />
                  </span>
                  <span className="text-[0.9375rem] text-foreground md:text-right">{status(set)}</span>
                </Link>
              </li>
            ))}
          </ul>
        )}
      </Container>
    </>
  );
}
