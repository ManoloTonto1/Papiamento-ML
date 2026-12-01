import { cn } from "@/lib/utils";

type Props = { done: number; total: number; label: string; tone?: "light" | "grape" };

export function ProgressBar({ done, total, label, tone = "grape" }: Props) {
  const percent = total === 0 ? 0 : Math.round((100 * done) / total);

  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={total}
      aria-valuenow={done}
      className={cn("h-1.5 w-full overflow-hidden rounded-full", tone === "grape" ? "bg-muted" : "bg-grape-foreground/20")}
    >
      <div
        className={cn("h-full origin-left rounded-full transition-[width] duration-500 ease-[var(--ease-out-expo)]", tone === "grape" ? "bg-grape" : "bg-grape-skin")}
        style={{ width: `${percent}%` }}
      />
    </div>
  );
}
