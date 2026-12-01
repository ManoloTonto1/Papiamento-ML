import { FOOTER_CREDIT } from "@/lib/site";
import { Container } from "./container";

export function Footer() {
  return (
    <footer className="mt-24 border-t">
      <Container className="py-8 text-sm text-muted-foreground">
        <p>{FOOTER_CREDIT}</p>
      </Container>
    </footer>
  );
}
