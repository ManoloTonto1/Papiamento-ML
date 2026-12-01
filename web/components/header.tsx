"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { NAV_ITEMS, PRODUCT_NAME } from "@/lib/site";
import { Container } from "./container";
import { Logo } from "./logo";

export function Header() {
  const pathname = usePathname();
  const isActive = (href: string) => (href === "/" ? pathname === "/" : pathname.startsWith(href));

  return (
    <header className="sticky top-0 z-(--z-sticky) bg-background">
      <Container className="flex min-h-16 flex-wrap items-center justify-between gap-x-6 py-2 md:h-20 md:py-0">
        <Link href="/" aria-label={`Grapeseed ${PRODUCT_NAME}, translate`} className="flex items-center gap-3 text-foreground">
          <Logo className="h-[1.375rem] w-auto md:h-6" />
          <span className="border-l border-input pl-3 text-[0.9375rem] text-muted-foreground">{PRODUCT_NAME}</span>
        </Link>
        <nav aria-label="Primary">
          <ul className="flex items-center gap-5 md:gap-7">
            {NAV_ITEMS.map((item) => (
              <li key={item.href}>
                <Link
                  href={item.href}
                  aria-current={isActive(item.href) ? "page" : undefined}
                  className="inline-block py-2 text-[0.9375rem] text-muted-foreground transition-colors hover:text-foreground aria-[current=page]:text-foreground aria-[current=page]:underline aria-[current=page]:decoration-1 aria-[current=page]:underline-offset-8"
                >
                  {item.label}
                </Link>
              </li>
            ))}
          </ul>
        </nav>
      </Container>
    </header>
  );
}
