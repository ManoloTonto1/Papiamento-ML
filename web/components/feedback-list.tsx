"use client";

import Link from "next/link";

import { getFeedback, type FeedbackItem } from "@/lib/api";
import { useRemote } from "@/lib/use-remote";
import { buttonVariants } from "./ui/button";
import { Container } from "./container";

const FEEDBACK_LIMIT = 200;
const loadFeedback = () => getFeedback(FEEDBACK_LIMIT);
const cell = "max-md:block max-md:px-0 max-md:py-1 max-md:before:mb-0.5 max-md:before:block max-md:before:text-xs max-md:before:text-muted-foreground max-md:before:content-[attr(data-label)] px-3 py-4 align-top";

function Row({ item }: { item: FeedbackItem }) {
  return (
    <tr className="border-b max-md:block max-md:py-4">
      <td data-label="When" className={`${cell} whitespace-nowrap text-muted-foreground`}>{item.created.slice(0, 10)}</td>
      <td data-label="Direction" className={`${cell} whitespace-nowrap`}>{item.direction}</td>
      <td data-label="Input" className={cell}>{item.input}</td>
      <td data-label="Model" className={cell}>{item.model_output}</td>
      <td data-label="Rating" className={cell}>{item.rating === "good" ? "Correct" : "Needs a fix"}</td>
      <td data-label="Your correction" className={cell}>
        {item.correction}
        {item.note && <span className="block text-sm text-muted-foreground">{item.note}</span>}
      </td>
    </tr>
  );
}

export function FeedbackList() {
  const { data, error } = useRemote(loadFeedback);

  return (
    <Container className="pt-12 md:pt-16">
      <h1 className="text-title">My feedback</h1>
      <p className="mt-3 max-w-xl text-muted-foreground" aria-live="polite">
        {data && `${data.total} ${data.total === 1 ? "rating" : "ratings"} so far. Saved to review/answers/translation_feedback.tsv.`}
      </p>
      {error && <p role="alert" className="mt-8 text-destructive">Could not load your feedback: {error}</p>}
      {data && data.items.length === 0 && (
        <div className="mt-10 max-w-xl">
          <p className="text-statement">Nothing rated yet.</p>
          <p className="mt-2 text-muted-foreground">Translate a sentence and mark it correct or needs a fix. It shows up here.</p>
          <Link href="/" className={`${buttonVariants()} mt-6`}>Translate something</Link>
        </div>
      )}
      {data && data.items.length > 0 && (
        <table className="mt-10 w-full text-left text-[0.9375rem]">
          <thead className="max-md:sr-only">
            <tr className="border-b text-sm text-muted-foreground">
              {["When", "Direction", "Input", "Model", "Rating", "Your correction"].map((head) => (
                <th key={head} scope="col" className="px-3 py-3 font-medium">{head}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.items.map((item, index) => (
              <Row key={`${item.created}-${index}`} item={item} />
            ))}
          </tbody>
        </table>
      )}
    </Container>
  );
}
