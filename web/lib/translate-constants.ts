import type { TranslateSource } from "./api";

export const SOURCE_OPTIONS: { value: TranslateSource; label: string }[] = [
  { value: "auto", label: "Detect language" },
  { value: "eng", label: "English → Papiamento" },
  { value: "pap", label: "Papiamento → English" },
];

export const HEALTH_POLL_MS = 4000;

export const DEBOUNCE_MS = 300;
