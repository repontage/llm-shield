"""
CLI adapter.

Commands:
  llm-shield sanitize          — anonymize stdin or a file
  llm-shield proxy             — start the OpenAI-compatible proxy server
  llm-shield check             — show what would be detected in a text
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="llm-shield: privacy-preserving LLM proxy")
console = Console()


@app.command()
def sanitize(
    file: Optional[Path] = typer.Argument(None, help="Input file (default: stdin)"),
    config: Path = typer.Option(Path("config/rules.yaml"), "--config", "-c"),
    show_mapping: bool = typer.Option(False, "--show-mapping", help="Print token mapping to stderr"),
) -> None:
    """Anonymize text from a file or stdin and print to stdout."""
    from llm_shield.core.engine import Shield

    shield = Shield.from_config(config)
    text = file.read_text(encoding="utf-8") if file else sys.stdin.read()
    result = shield.anonymize(text)

    sys.stdout.write(result.anonymized)

    if show_mapping:
        console.print("\n[bold]Token mapping:[/bold]", file=sys.stderr)
        for token, original in result.mapping.items():
            console.print(f"  {token} → {original}", file=sys.stderr)


@app.command()
def check(
    file: Optional[Path] = typer.Argument(None, help="Input file (default: stdin)"),
    config: Path = typer.Option(Path("config/rules.yaml"), "--config", "-c"),
) -> None:
    """Show detected sensitive spans without anonymizing."""
    from llm_shield.core.engine import Shield

    shield = Shield.from_config(config)
    text = file.read_text(encoding="utf-8") if file else sys.stdin.read()
    result = shield.anonymize(text)

    if not result.spans:
        console.print("[green]No sensitive data detected.[/green]")
        return

    table = Table(title="Detected sensitive spans")
    table.add_column("Label", style="bold red")
    table.add_column("Value")
    table.add_column("Detector", style="dim")

    for span in result.spans:
        table.add_row(span.label, span.original, span.detector)

    console.print(table)


@app.command()
def proxy(
    port: int = typer.Option(8080, "--port", "-p"),
    upstream: str = typer.Option("https://api.openai.com", "--upstream", "-u"),
    config: Path = typer.Option(Path("config/rules.yaml"), "--config", "-c"),
    host: str = typer.Option("127.0.0.1", "--host"),
) -> None:
    """Start the OpenAI-compatible proxy server."""
    import uvicorn
    from llm_shield.core.engine import Shield
    from llm_shield.adapters.proxy.server import app as proxy_app, init

    shield = Shield.from_config(config)
    init(shield, upstream)

    console.print(f"[bold green]llm-shield proxy[/bold green] listening on http://{host}:{port}")
    console.print(f"  Upstream:  {upstream}")
    console.print(f"  Config:    {config}")
    if shield.router.enabled:
        console.print(f"  Routing:   score ≥ {shield._config.router.threshold} → {shield._config.router.ollama_url}")
    else:
        console.print("  Routing:   disabled (all requests → upstream)")
    console.print(f"  Dashboard: http://{host}:{port}/dashboard/")

    uvicorn.run(proxy_app, host=host, port=port)


if __name__ == "__main__":
    app()
