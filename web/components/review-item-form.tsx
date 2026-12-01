"use client";

import type { ReviewAnswer, ReviewItem, ReviewSetDetail } from "@/lib/api";
import { cn } from "@/lib/utils";
import { MarkdownText } from "./markdown-text";
import { Button } from "./ui/button";
import { Input, Label, Textarea } from "./ui/field";

type Props = {
  set: ReviewSetDetail;
  item: ReviewItem;
  formId: string;
  onChange: (answer: ReviewAnswer) => void;
  answer: ReviewAnswer;
};

const EXPLANATION_HELP = "Optional. Why it is right, when it changes, examples. Saved with your answer and read by the model that writes training data.";
const TALL_COLUMNS = ["answer", "explanation"];
const CHOICE_LABELS: Record<string, string> = { y: "yes", n: "no" };

export function initialAnswer(set: ReviewSetDetail, item: ReviewItem): ReviewAnswer {
  return Object.fromEntries(
    set.edit.map((column) => {
      const saved = item.answer[column];
      if (saved != null) return [column, saved];
      const draft = set.prefill[column];
      return [column, (draft ? item.src[draft] : null) ?? ""];
    }),
  );
}

export function hintFor(set: ReviewSetDetail): string | null {
  if (set.key === "20") return "Type your answer, or leave it empty to skip. OK means the draft in the question is right.";
  if (Object.keys(set.prefill).length > 0) return "The boxes start with the draft. Leave them as they are if the draft is right.";
  return null;
}

export function ReviewItemForm({ set, item, formId, answer, onChange }: Props) {
  const firstText = set.edit.find((column) => !set.choices[column]);
  const labelOf = (column: string) => set.labels[column] ?? column;
  const shown = set.show.filter((column) => item.src[column]);

  const handleChoice = (column: string, value: string) => {
    onChange({ ...answer, [column]: answer[column] === value ? "" : value });
  };

  return (
    <div id={formId}>
      <dl className="grid gap-6">
        {shown.map((column) => (
          <div key={column}>
            <dt className="text-sm text-muted-foreground">{labelOf(column)}</dt>
            <dd className="mt-1 whitespace-pre-wrap text-lg">
              <MarkdownText text={item.src[column] ?? ""} />
            </dd>
          </div>
        ))}
      </dl>
      <div className="mt-8 grid gap-6 border-t pt-8">
        {set.edit.map((column) => {
          const choices = set.choices[column];
          const id = `${formId}-${column}`;
          const required = set.required === column;
          if (choices) {
            return (
              <div key={column} role="group" aria-labelledby={`${id}-label`}>
                <p id={`${id}-label`} className="mb-1.5 text-sm text-muted-foreground">
                  {labelOf(column)}
                  {required && " (required)"}
                </p>
                <div className="flex flex-wrap gap-3">
                  {choices.map((choice) => (
                    <Button
                      key={choice}
                      variant={answer[column]?.toLowerCase() === choice ? "selected" : "outline"}
                      aria-pressed={answer[column]?.toLowerCase() === choice}
                      onClick={() => handleChoice(column, choice)}
                    >
                      {CHOICE_LABELS[choice] ?? choice}
                    </Button>
                  ))}
                </div>
              </div>
            );
          }
          const isLong = TALL_COLUMNS.includes(column) || column.endsWith("_fixed") || column === "notes";
          return (
            <div key={column}>
              <Label htmlFor={id} className={column === "explanation" ? "mb-0.5" : undefined}>{labelOf(column)}</Label>
              {column === "explanation" && <p id={`${id}-help`} className="mb-1.5 text-sm text-muted-foreground">{EXPLANATION_HELP}</p>}
              {isLong ? (
                <Textarea
                  id={id}
                  rows={TALL_COLUMNS.includes(column) ? 4 : 2}
                  value={answer[column] ?? ""}
                  autoFocus={column === firstText}
                  className={cn(column === "answer" && "text-lg")}
                  aria-describedby={column === "explanation" ? `${id}-help` : undefined}
                  onChange={(event) => onChange({ ...answer, [column]: event.target.value })}
                />
              ) : (
                <Input id={id} value={answer[column] ?? ""} autoFocus={column === firstText} onChange={(event) => onChange({ ...answer, [column]: event.target.value })} />
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
