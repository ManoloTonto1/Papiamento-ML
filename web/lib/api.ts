import { z } from "zod";

const languageSchema = z.enum(["eng", "pap"]);

export const healthSchema = z.object({
  ok: z.boolean(),
  models: z.enum(["ready", "loading", "error"]),
  device: z.string(),
});

export const translationSchema = z.object({
  src: languageSchema,
  tgt: languageSchema,
  translation: z.string(),
  model: z.string(),
});

export const feedbackItemSchema = z.object({
  created: z.string(),
  direction: z.string(),
  input: z.string(),
  model_output: z.string(),
  rating: z.enum(["good", "bad"]),
  correction: z.string().default(""),
  note: z.string().default(""),
});

export const feedbackListSchema = z.object({
  total: z.number(),
  items: z.array(feedbackItemSchema),
});

export const feedbackSavedSchema = z.object({ total: z.number() });

export const reviewSetSchema = z.object({
  key: z.string(),
  title: z.string(),
  minutes: z.string(),
  total: z.number(),
  done: z.number(),
});

export const reviewItemSchema = z.object({
  id: z.string(),
  rid: z.string(),
  order: z.number(),
  src: z.record(z.string(), z.string().nullable()),
  answer: z.record(z.string(), z.string().nullable()),
  done: z.boolean(),
});

export const reviewSetDetailSchema = z.object({
  key: z.string(),
  title: z.string(),
  show: z.array(z.string()),
  edit: z.array(z.string()),
  prefill: z.record(z.string(), z.string()),
  choices: z.record(z.string(), z.array(z.string())),
  required: z.string().nullable(),
  labels: z.record(z.string(), z.string()),
  items: z.array(reviewItemSchema),
});

export type Health = z.infer<typeof healthSchema>;
export type Translation = z.infer<typeof translationSchema>;
export type TranslateSource = "auto" | z.infer<typeof languageSchema>;
export type FeedbackItem = z.infer<typeof feedbackItemSchema>;
export type FeedbackList = z.infer<typeof feedbackListSchema>;
export type FeedbackRating = FeedbackItem["rating"];
export type ReviewSet = z.infer<typeof reviewSetSchema>;
export type ReviewItem = z.infer<typeof reviewItemSchema>;
export type ReviewSetDetail = z.infer<typeof reviewSetDetailSchema>;
export type ReviewAnswer = Record<string, string>;
export type FeedbackPayload = Omit<FeedbackItem, "created"> & { model: string };

const errorSchema = z.object({ detail: z.unknown() });

async function request<S extends z.ZodType>(path: string, schema: S, init?: RequestInit): Promise<z.infer<S>> {
  const response = await fetch(path, { ...init, headers: { "Content-Type": "application/json", ...init?.headers } });
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const parsed = errorSchema.safeParse(body);
    const detail = parsed.success && typeof parsed.data.detail === "string" ? parsed.data.detail : response.statusText;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return schema.parse(body);
}

const post = (body: unknown): RequestInit => ({ method: "POST", body: JSON.stringify(body) });

export const getHealth = () => request("/health", healthSchema);

export const translate = (text: string, src: TranslateSource, signal: AbortSignal) =>
  request("/api/translate", translationSchema, { ...post({ text, src }), signal });

export const sendFeedback = (payload: FeedbackPayload) => request("/api/feedback", feedbackSavedSchema, post(payload));

export const getFeedback = (limit: number) => request(`/api/feedback?limit=${limit}`, feedbackListSchema);

export const getReviewSets = () => request("/api/review/sets", z.array(reviewSetSchema));

export const getReviewSet = (key: string) => request(`/api/review/${encodeURIComponent(key)}`, reviewSetDetailSchema);

export const saveReviewAnswer = (key: string, rid: string, answer: ReviewAnswer) =>
  request(`/api/review/${encodeURIComponent(key)}/${encodeURIComponent(rid)}`, z.unknown(), {
    method: "PUT",
    body: JSON.stringify({ answer }),
  });
