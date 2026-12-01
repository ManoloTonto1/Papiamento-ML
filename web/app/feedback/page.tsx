import type { Metadata } from "next";

import { FeedbackList } from "@/components/feedback-list";

export const metadata: Metadata = { title: "My feedback" };

export default function FeedbackPage() {
  return <FeedbackList />;
}
