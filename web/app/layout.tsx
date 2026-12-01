import type { Metadata } from "next";
import { Anton, Manrope } from "next/font/google";

import { Footer } from "@/components/footer";
import { Header } from "@/components/header";
import { cn } from "@/lib/utils";
import "./globals.css";

const manrope = Manrope({ subsets: ["latin"], weight: ["400", "500", "600"], variable: "--font-manrope", display: "swap" });
const anton = Anton({ subsets: ["latin"], weight: "400", variable: "--font-anton", display: "swap", preload: false });

export const metadata: Metadata = {
  title: { default: "Papiamento by Grapeseed", template: "%s · Papiamento" },
  description: "Translate between English and Aruban Papiamento, rate the result, and review the test data.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={cn(manrope.variable, anton.variable)}>
      <body className="min-h-svh bg-background text-foreground antialiased">
        <a href="#main" className="skip-link sr-only focus:not-sr-only">
          Skip to content
        </a>
        <Header />
        <main id="main">{children}</main>
        <Footer />
      </body>
    </html>
  );
}
