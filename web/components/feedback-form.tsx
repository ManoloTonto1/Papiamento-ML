"use client";

import { useState } from "react";

import { sendFeedback, type FeedbackRating, type Translation } from "@/lib/api";
import { Button } from "./ui/button";
import { Input, Label, Textarea } from "./ui/field";

type Props = { input: string; result: Translation; disabled: boolean };
type Status = { kind: "idle" } | { kind: "saving" } | { kind: "saved"; total: number } | { kind: "error"; message: string };

const RATINGS: { value: FeedbackRating; label: string }[] = [
  { value: "good", label: "Correct" },
  { value: "bad", label: "Needs a fix" },
];

export function FeedbackForm({ input, result, disabled }: Props) {
  const [rating, setRating] = useState<FeedbackRating | null>(null);
  const [correction, setCorrection] = useState(result.translation);
  const [note, setNote] = useState("");
  const [status, setStatus] = useState<Status>({ kind: "idle" });

  const locked = disabled || status.kind === "saving" || status.kind === "saved";

  const handleRate = (value: FeedbackRating) => {
    if (locked) return;
    setRating(value);
  };

  const handleSend = async () => {
    if (!rating || locked) return;
    setStatus({ kind: "saving" });
    try {
      const fix = correction.trim();
      const saved = await sendFeedback({
        direction: `${result.src}->${result.tgt}`,
        input,
        model_output: result.translation,
        model: result.model,
        rating,
        correction: rating === "bad" && fix !== result.translation ? fix : "",
        note: note.trim(),
      });
      setStatus({ kind: "saved", total: saved.total });
    } catch (failure) {
      setStatus({ kind: "error", message: failure instanceof Error ? failure.message : "Could not save" });
    }
  };

  return (
    <section aria-labelledby="rate-heading" className="rise mt-10 max-w-3xl">
      <h2 id="rate-heading" className="text-statement">
        Is this translation right?
      </h2>
      <p className="mt-1 text-muted-foreground">Your answer is used to test and train the next version.</p>
      <div role="group" aria-labelledby="rate-heading" className="mt-5 flex flex-wrap gap-3">
        {RATINGS.map((option) => (
          <Button
            key={option.value}
            variant={rating === option.value ? "selected" : "outline"}
            aria-pressed={rating === option.value}
            disabled={locked}
            onClick={() => handleRate(option.value)}
          >
            {option.label}
          </Button>
        ))}
      </div>
      {rating === "bad" && (
        <div className="rise mt-6 grid gap-5">
          <div>
            <Label htmlFor="correction">Correct translation</Label>
            <Textarea id="correction" rows={3} value={correction} disabled={locked} onChange={(event) => setCorrection(event.target.value)} />
          </div>
          <div>
            <Label htmlFor="note">What was wrong? (optional)</Label>
            <Input id="note" value={note} disabled={locked} placeholder="Wrong number, missing word, Curaçao spelling" onChange={(event) => setNote(event.target.value)} />
          </div>
        </div>
      )}
      <div className="mt-6 flex flex-wrap items-center gap-4">
        <Button disabled={!rating || locked} title={rating ? undefined : "Rate the translation first"} onClick={handleSend}>
          {status.kind === "saving" ? "Saving" : "Send feedback"}
        </Button>
        <p role={status.kind === "error" ? "alert" : "status"} className="text-sm text-muted-foreground">
          {status.kind === "saved" && `Thanks, saved (${status.total} so far).`}
          {status.kind === "error" && `Not saved: ${status.message}`}
        </p>
      </div>
    </section>
  );
}
