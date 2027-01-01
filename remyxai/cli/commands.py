"""
RemyxAI CLI — entry point and command-group registrations.
"""
import click
from remyxai.cli.search_actions import (
    handle_search,
    handle_info,
    handle_list,
    handle_stats,
)
from remyxai.cli.recommendation_actions import (
    handle_papers_digest,
    handle_papers_list,
    handle_papers_refresh,
    handle_refresh_status,
)
from remyxai.cli.interest_actions import (
    handle_interests_list,
    handle_interests_get,
    handle_interests_create,
    handle_interests_create_from_repo,
    handle_interests_create_from_project,
    handle_interests_update,
    handle_interests_delete,
    handle_interests_toggle,
)
from remyxai.cli.outrider_actions import (
    PROVIDER_CHOICES,
    AGENT_CHOICES,
    SECRET_PROVIDER_CHOICES,
    _parse_bulk_repos_tsv,
    _run_bulk,
    handle_outrider_init,
    handle_outrider_trigger,
    handle_set_provider_secret,
    handle_outrider_bind,
    handle_outrider_preflight,
)
from remyxai.cli.outrider_local import (
    TWO_TIER_BACKEND_CHOICES,
    handle_outrider_setup_local,
)


@click.group()
def cli():
    """RemyxAI CLI — ExperimentOps for AI development."""
    pass


@cli.group()
def search():
    """
    Search and discover research assets (papers + Docker images).
    
    Find research papers, containerized implementations, and related assets.
    """
    pass


@search.command("query")
@click.argument("query_text")
@click.option("--max-results", "-n", default=10, help="Maximum results to return")
@click.option("--category", "-c", multiple=True, help="Filter by arXiv category")
@click.option("--docker/--no-docker", default=None, help="Filter by Docker availability")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), help="Output format")
def search_query_cmd(query_text, max_results, category, docker, output_format):
    """
    Search for research assets in the Remyx catalog.
    
    Examples:
    
      # Search all assets
      remyxai search query "data synthesis"
      
      # Search only assets with Docker images
      remyxai search query "data synthesis" --docker
      
      # Search with filters
      remyxai search query "machine learning" --docker -c cs.LG -n 5
      
      # Machine-readable output
      remyxai search query "data synthesis" --format json | jq -r '.assets[].arxiv_id'
    """
    try:
        categories = list(category) if category else None
        
        has_docker_filter = None
        if docker is True:
            has_docker_filter = True
        elif docker is False:
            has_docker_filter = False
        
        handle_search(
            query_text, 
            max_results=max_results, 
            categories=categories,
            has_docker=has_docker_filter,
            output_format=output_format
        )
    except Exception as e:
        click.echo(f"❌ Error searching assets: {e}", err=True)


@search.command("info")
@click.argument("arxiv_id")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), help="Output format")
def info_cmd(arxiv_id, output_format):
    """
    Get detailed information about a specific asset.
    
    Examples:
    
      remyxai search info 2010.11929v2
      remyxai search info 2010.11929v2 --format json
      remyxai search info 2010.11929v2 -f json | jq -r .docker_image
    """
    try:
        handle_info(arxiv_id, output_format=output_format)
    except Exception as e:
        click.echo(f"❌ Error getting asset info: {e}", err=True)


@search.command("list")
@click.option("--limit", "-n", default=20, help="Number of assets to list")
@click.option("--offset", "-o", default=0, help="Pagination offset")
@click.option("--category", "-c", multiple=True, help="Filter by arXiv category")
@click.option("--docker/--no-docker", default=None, help="Filter by Docker availability")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), help="Output format")
def list_cmd(limit, offset, category, docker, output_format):
    """
    List recently added research assets.
    
    Examples:
    
      remyxai search list
      remyxai search list --docker
      remyxai search list -n 10 -c cs.CV
      
      # Machine-readable output
      remyxai search list --docker --format json | jq -r '.assets[].docker_image'
    """
    try:
        categories = list(category) if category else None
        
        has_docker_filter = None
        if docker is True:
            has_docker_filter = True
        elif docker is False:
            has_docker_filter = False
        
        handle_list(
            limit=limit, 
            offset=offset, 
            categories=categories,
            has_docker=has_docker_filter,
            output_format=output_format
        )
    except Exception as e:
        click.echo(f"❌ Error listing assets: {e}", err=True)


@search.command("stats")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), help="Output format")
def stats_cmd(output_format):
    """
    Show statistics about available research assets.
    
    Examples:
    
      remyxai search stats
      remyxai search stats --format json | jq .assets_with_docker
    """
    try:
        handle_stats(output_format=output_format)
    except Exception as e:
        click.echo(f"❌ Error getting stats: {e}", err=True)


# =============================================================================
# papers — daily recommendations
# =============================================================================

@cli.group()
def papers():
    """
    Daily recommendations from Remyx AI GitRank.

    Gemini-ranked arXiv papers (and soon GitHub repos) matched to your
    Research Interests.
    """
    pass


@papers.command("digest")
@click.option("--limit", "-n", default=5, show_default=True,
              help="Max items per Research Interest.")
@click.option("--period", "-p", default="today", show_default=True,
              type=click.Choice(["today", "week", "all"]))
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), show_default=True)
@click.option("--full", is_flag=True, default=False,
              help="Show full reasoning text without truncation.")
def papers_digest(limit, period, output_format, full):
    """
    Show recommendations grouped by Research Interest.

    Examples:

      remyxai papers digest
      remyxai papers digest --period week --limit 3
      remyxai papers digest --full
      remyxai papers digest --format json | jq .interests[0].recommendations
    """
    handle_papers_digest(limit=limit, period=period, output_format=output_format, full=full)


@papers.command("list")
@click.option("--interest", "-i", default=None,
              help="Filter by Research Interest name or UUID.")
@click.option("--limit", "-n", default=20, show_default=True,
              help="Max results (1-50).")
@click.option("--period", "-p", default="all", show_default=True,
              type=click.Choice(["today", "week", "all"]))
@click.option("--source-type", "-s", default=None,
              help="Filter by source type: arxiv_paper, github_repo, etc.")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), show_default=True)
@click.option("--full", is_flag=True, default=False,
              help="Show full reasoning text without truncation.")
def papers_list(interest, limit, period, source_type, output_format, full):
    """
    List recommendations (flat view, optionally filtered).

    Examples:

      remyxai papers list --period today
      remyxai papers list --interest "Reinforcement Learning" --period today
      remyxai papers list --source-type arxiv_paper --period week
      remyxai papers list --format json
      remyxai papers list --full
    """
    handle_papers_list(
        interest_id=interest,
        limit=limit,
        period=period,
        source_type=source_type,
        output_format=output_format,
        full=full,
    )


@papers.command("refresh")
@click.option("--interest", "-i", default=None,
              help="Refresh one interest by name or UUID (omit to refresh all active).")
@click.option("--num-results", "-n", default=None, type=int,
              help="Items per interest (defaults to interest.daily_count).")
@click.option("--wait", "-w", is_flag=True, default=False,
              help="Block until all tasks complete.")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), show_default=True)
def papers_refresh(interest, num_results, wait, output_format):
    """
    Trigger a fresh Gemini re-ranking run for your Research Interests.

    Cold-start (first run, empty pool) takes 40-120s. Subsequent runs
    are served from the pre-ranked pool in ~200ms.

    Examples:

      remyxai papers refresh --wait
      remyxai papers refresh --interest "Reinforcement Learning" --wait
      remyxai papers refresh --interest "Reinforcement Learning" --num-results 5 --wait
    """
    handle_papers_refresh(
        interest_id=interest,
        num_results=num_results,
        wait=wait,
        output_format=output_format,
    )


@papers.command("refresh-status")
@click.argument("task_id")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), show_default=True)
def papers_refresh_status(task_id, output_format):
    """
    Poll the status of a refresh task.

    Example:

      remyxai papers refresh-status a1b2c3d4-0000-0000-0000-000000000000
    """
    handle_refresh_status(task_id=task_id, output_format=output_format)


# =============================================================================
# interests — Research Interest profile management
# =============================================================================

@cli.group()
def interests():
    """
    Manage Research Interest profiles.

    Each profile has a name, a natural-language context describing what to
    track, and a daily recommendation count. The recommendation pipeline
    uses the context to match papers, GitHub repos, and future sources —
    no changes needed here when new sources are added to GitRank.
    """
    pass


@interests.command("list")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), show_default=True)
def interests_list(output_format):
    """
    List all Research Interest profiles.

    Examples:

      remyxai interests list
      remyxai interests list --format json
    """
    handle_interests_list(output_format=output_format)


@interests.command("get")
@click.option("--interest", "-i", required=True,
              help="Interest name or UUID.")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), show_default=True)
def interests_get(interest, output_format):
    """
    Show a single Research Interest.

    Example:

      remyxai interests get --interest "Reinforcement Learning"
    """
    handle_interests_get(interest_id=interest, output_format=output_format)


@interests.command("create")
@click.option("--name", "-n", default=None,
              help="Short label, e.g. 'RAG & Retrieval'.")
@click.option("--context", "-c", default=None,
              help="Natural language description, or a HuggingFace/GitHub URL.")
@click.option("--daily-count", "-d", default=2, show_default=True,
              help="Recommendations per day (1-10).")
@click.option("--inactive", is_flag=True, default=False,
              help="Create as inactive (excluded from daily digest until toggled).")
@click.option("--refresh/--no-refresh", default=True, show_default=True,
              help="Kick off a recommendations refresh after creation.")
@click.option("--wait", "-w", is_flag=True, default=False,
              help="Block until the recommendations refresh completes.")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), show_default=True)
def interests_create(name, context, daily_count, inactive, refresh, wait,
                     output_format):
    """
    Create a new Research Interest profile.

    Prompts interactively if --name or --context are not supplied. By
    default it also kicks off a recommendations refresh so the interest is
    populated; pass --no-refresh to skip, or --wait to block until ready.

    Examples:

      remyxai interests create

      remyxai interests create \\
        --name "LLM Efficiency" \\
        --context "Quantization, speculative decoding, KV cache compression" \\
        --daily-count 3 --wait
    """
    handle_interests_create(
        name=name,
        context=context,
        daily_count=daily_count,
        inactive=inactive,
        refresh=refresh,
        wait=wait,
        output_format=output_format,
    )


@interests.command("from-repo")
@click.argument("repo_url")
@click.option("--name", "-n", default=None,
              help="Interest name (defaults to the repo name).")
@click.option("--daily-count", "-d", default=2, show_default=True,
              help="Recommendations per day (1-10).")
@click.option("--inactive", is_flag=True, default=False,
              help="Create as inactive (excluded from daily digest until toggled).")
@click.option("--automate", default="none", show_default=True,
              type=click.Choice(["none", "review", "auto"]),
              help="Automate paper PRs on this repo: 'none' (Not now), "
                   "'review' (open a setup PR to review), or "
                   "'auto' (set it up + merge + first run).")
@click.option("--timeout", default=300, show_default=True,
              help="Seconds to wait for repo analysis before giving up.")
@click.option("--refresh/--no-refresh", default=True, show_default=True,
              help="Kick off a recommendations refresh after creation.")
@click.option("--wait", "-w", is_flag=True, default=False,
              help="Block until the recommendations refresh completes.")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), show_default=True)
def interests_from_repo(repo_url, name, daily_count, inactive, automate,
                        timeout, refresh, wait, output_format):
    """
    Create a Research Interest from a GitHub repo.

    Analyzes REPO_URL to generate a profile, then creates the interest
    linked to the repo — which dispatches experiment-history extraction.
    Paper-PR automation defaults to "Not now"; opt in with --automate.
    A recommendations refresh is kicked off by default (--no-refresh to
    skip, --wait to block until ready).

    Examples:

      remyxai interests from-repo https://github.com/remyxai/outrider

      remyxai interests from-repo https://github.com/remyxai/outrider \\
        --name "Outrider" --daily-count 3 --automate review --wait
    """
    handle_interests_create_from_repo(
        repo_url=repo_url,
        name=name,
        daily_count=daily_count,
        inactive=inactive,
        automate=automate,
        timeout=timeout,
        refresh=refresh,
        wait=wait,
        output_format=output_format,
    )


@interests.command("from-project")
@click.argument("project")
@click.option("--name", "-n", default=None,
              help="Interest name (defaults to a project-derived name).")
@click.option("--daily-count", "-d", default=2, show_default=True,
              help="Recommendations per day (1-10).")
@click.option("--inactive", is_flag=True, default=False,
              help="Create as inactive (excluded from daily digest until toggled).")
@click.option("--include-experiment", "-e", multiple=True,
              help="Experiment name or UUID to track (repeatable). "
                   "Omit to track all experiments on the project.")
@click.option("--no-auto-update", is_flag=True, default=False,
              help="Do not auto-refresh context as new experiments land.")
@click.option("--refresh/--no-refresh", default=True, show_default=True,
              help="Kick off a recommendations refresh after creation.")
@click.option("--wait", "-w", is_flag=True, default=False,
              help="Block until context build + recommendations refresh complete "
                   "(recommended for project interests).")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), show_default=True)
def interests_from_project(project, name, daily_count, inactive,
                           include_experiment, no_auto_update, refresh, wait,
                           output_format):
    """
    Create a Research Interest from a project.

    PROJECT is a project name or UUID. The server builds the interest
    context from the project's experiments. By default it tracks every
    experiment and keeps the context fresh as new ones are added. A
    recommendations refresh is kicked off by default — use --wait so it
    runs after the async context build finishes.

    Examples:

      remyxai interests from-project "Spatial VQA" --wait

      remyxai interests from-project 1a2b3c4d-... \\
        -e "baseline-run" -e "dpo-v2" --no-auto-update
    """
    handle_interests_create_from_project(
        project=project,
        name=name,
        daily_count=daily_count,
        inactive=inactive,
        include_experiment=include_experiment,
        no_auto_update=no_auto_update,
        refresh=refresh,
        wait=wait,
        output_format=output_format,
    )


@interests.command("update")
@click.option("--interest", "-i", required=True,
              help="Interest name or UUID.")
@click.option("--name", "-n", default=None, help="New name.")
@click.option("--context", "-c", default=None,
              help="New context — invalidates the recommendation pool.")
@click.option("--daily-count", "-d", default=None, type=int,
              help="New daily recommendation count.")
@click.option("--activate", "is_active", flag_value=True, default=None,
              help="Set active.")
@click.option("--deactivate", "is_active", flag_value=False,
              help="Set inactive.")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), show_default=True)
def interests_update(interest, name, context, daily_count, is_active, output_format):
    """
    Update a Research Interest.

    Changing --context or --name clears the cached recommendation pool;
    run `remyxai papers refresh` afterwards to rebuild it.

    Examples:

      remyxai interests update --interest "Reinforcement Learning" --daily-count 5
      remyxai interests update --interest "Reinforcement Learning" --context "New research focus..."
      remyxai interests update --interest "Reinforcement Learning" --deactivate
    """
    handle_interests_update(
        interest_id=interest,
        name=name,
        context=context,
        daily_count=daily_count,
        is_active=is_active,
        output_format=output_format,
    )


@interests.command("delete")
@click.option("--interest", "-i", required=True,
              help="Interest name or UUID.")
@click.option("--yes", "-y", is_flag=True, default=False,
              help="Skip confirmation prompt.")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), show_default=True)
def interests_delete(interest, yes, output_format):
    """
    Delete a Research Interest and all its recommendations.

    Examples:

      remyxai interests delete --interest "Reinforcement Learning"
      remyxai interests delete --interest "Reinforcement Learning" --yes
    """
    handle_interests_delete(
        interest_id=interest,
        yes=yes,
        output_format=output_format,
    )


@interests.command("toggle")
@click.option("--interest", "-i", required=True,
              help="Interest name or UUID.")
@click.option("--format", "-f", "output_format", default="text",
              type=click.Choice(["text", "json"]), show_default=True)
def interests_toggle(interest, output_format):
    """
    Toggle a Research Interest between active and inactive.

    Example:

      remyxai interests toggle --interest "Reinforcement Learning"
    """
    handle_interests_toggle(
        interest_id=interest,
        output_format=output_format,
    )


# =============================================================================
# outrider — install the Outrider GitHub Action on the current repo
# =============================================================================

@cli.group()
def outrider():
    """
    Manage the Outrider GitHub Action.

    Outrider is a GitHub Action that scouts arXiv weekly for your repo,
    picks the most implementable paper for your codebase, and opens a
    draft PR wiring it into an existing call site. See:

      https://github.com/remyxai/outrider
    """
    pass


@outrider.command("init")
@click.option("--repo", "repo", default=None,
              help=(
                  "Target repo as owner/name or a GitHub URL. Defaults to "
                  "detecting from the current directory's git remote."
              ))
@click.option("--interest", "-i", "interest_id", default=None,
              help="Remyx ResearchInterest UUID. Get it from engine.remyx.ai.")
@click.option("--auto-interest", is_flag=True, default=False,
              help=(
                  "Auto-create the ResearchInterest from this repo (calls "
                  "engine.remyx.ai). Mutually exclusive with --interest."
              ))
@click.option("--mode", type=click.Choice(["auto", "review", "off"]),
              default="auto", show_default=True,
              help=(
                  "auto: provision + merge the setup PR + start the first run "
                  "(\"set it up for me\"). review: provision + open a setup PR "
                  "to review. off: create the interest only."
              ))
@click.option("--anthropic-key", "anthropic_key", default=None,
              help=(
                  "Anthropic API key to connect as the model provider. "
                  "(The engine lists this integration as \"Claude Code\" — "
                  "that is its name there, not an agent selection; the "
                  "coding agent is a separate axis.) Falls back to "
                  "$ANTHROPIC_API_KEY. Only used if one isn't already "
                  "connected."
              ))
@click.option("--single-tier", "single_tier", is_flag=True, default=False,
              help=(
                  "Install the plain single-file workflow instead of the "
                  "default two-tier drafter/refiner setup."
              ))
@click.option("--agent", "agent",
              type=click.Choice(AGENT_CHOICES),
              default=None,
              help=(
                  "Which coding-agent CLI runs the implementation "
                  "(claude, codex, backboard). A separate axis from "
                  "--provider, which picks the model. NOTE: `init` "
                  "provisions server-side, so this only takes effect on an "
                  "engine that supports the agent axis — the CLI reads the "
                  "provisioned workflow back and tells you if it was "
                  "ignored. `outrider setup-local --agent` works today on "
                  "any engine."
              ))
@click.option("--provider", "provider",
              type=click.Choice(PROVIDER_CHOICES),
              default=None,
              help=(
                  "Model provider for BOTH tiers: anthropic, zai (Z.ai), "
                  "or moonshot (Moonshot AI). This is the model axis — the "
                  "coding agent is picked separately. Defaults to your "
                  "connected provider. Override a single tier with "
                  "--drafter-provider / --refiner-provider. Each tier needs a "
                  "key: connected at engine.remyx.ai/integrations, or in this "
                  "shell as ANTHROPIC_API_KEY / ZAI_API_KEY / "
                  "MOONSHOT_API_KEY (init pushes it to the repo)."
              ))
@click.option("--model", "model", default=None,
              help=(
                  "Model id for BOTH tiers (e.g. claude-opus-4-8, glm-5.2, "
                  "kimi-k3). Defaults to each provider's default model per "
                  "tier. Override a single tier with --drafter-model / "
                  "--refiner-model."
              ))
@click.option("--drafter-provider", "drafter_provider",
              type=click.Choice(PROVIDER_CHOICES),
              default=None,
              help=("Provider for the daily drafter tier only: anthropic | "
                    "zai | moonshot (two-tier)."))
@click.option("--drafter-model", "drafter_model", default=None,
              help="Model id for the daily drafter tier only (two-tier).")
@click.option("--refiner-provider", "refiner_provider",
              type=click.Choice(PROVIDER_CHOICES),
              default=None,
              help=("Provider for the weekly refiner tier only: anthropic | "
                    "zai | moonshot (two-tier)."))
@click.option("--refiner-model", "refiner_model", default=None,
              help="Model id for the weekly refiner tier only (two-tier).")
@click.option("--force", "force", is_flag=True, default=False,
              help=(
                  "Re-provision a repo that's already set up, so the engine "
                  "rewrites its workflow files with this tier config. Without "
                  "it, provisioning reports \"already enabled\" and leaves "
                  "them alone. Requires an engine with force support "
                  "(remyxai/remyx#558); older ones ignore it."
              ))
# The destination variable stays `byok`: that is the concept name the ticket,
# the engine payload, and the stored `model_key_source` value all use. The
# flag names the effect, which is what a customer needs to read.
@click.option("--github-secrets-only", "byok", is_flag=True, default=False,
              help=(
                  "Keep your model-provider key in exactly one place: this "
                  "repo's GitHub Actions secrets, where the run reads it. "
                  "The key is encrypted on this machine against the repo's "
                  "own public key, so Remyx relays ciphertext it cannot "
                  "decrypt and stores no copy, and nothing is connected to "
                  "your Remyx account. Run tracking is unaffected."
              ))
@click.option("--skip-key-check", "skip_key_check", is_flag=True, default=False,
              help=(
                  "Provision even when a tier's provider has no API key here "
                  "or connected. The install will fail auth on its first run "
                  "until you set the secret (see `outrider "
                  "set-provider-secret`)."
              ))
@click.option("--no-wait", is_flag=True, default=False,
              help=(
                  "Don't block polling for the App install or provisioning to "
                  "finish; print next steps and return."
              ))
@click.option("--bulk-repos", "bulk_repos", type=click.Path(), default=None,
              help=(
                  "Path to a TSV mapping repos to ResearchInterest UUIDs "
                  "(\"owner/name<TAB>uuid\"). Loops `init` over each row "
                  "sequentially. Mutually exclusive with --repo / --interest "
                  "/ --auto-interest."
              ))
@click.option("--pace", "pace_s", type=int, default=3, show_default=True,
              help="Seconds to wait between repos in --bulk-repos mode.")
@click.option("--dry-run", is_flag=True, default=False,
              help="Print the plan and exit without making any changes.")
@click.option("--yes", "-y", "skip_confirm", is_flag=True, default=False,
              help=(
                  "Run non-interactively: skip the 'Proceed?' confirmation and "
                  "provision right away. Without it, init prints the plan and "
                  "waits for you to confirm. Use it for scripts / bulk installs."
              ))
def outrider_init(
    repo, interest_id, auto_interest, mode, anthropic_key,
    single_tier, agent, provider, model,
    drafter_provider, drafter_model, refiner_provider, refiner_model,
    force, skip_key_check, byok,
    no_wait, bulk_repos, pace_s, dry_run, skip_confirm,
):
    """
    Set up Outrider on a GitHub repo.

    Drives the Remyx engine to do the same "set it up for me" flow as the
    web app: the Remyx GitHub App (remyx-ai[bot]) sets the repo secrets,
    writes the workflow, opens a bot-authored setup PR, and — in auto mode
    — merges it and fires the first run. Your local git is never touched,
    and the ordinary single-provider install needs nothing but your
    REMYXAI_API_KEY. (Only a tier pointed at a provider you haven't
    connected pulls in your `gh` — that key has to come from this shell.)

    By default this installs the **two-tier** setup: a daily *drafter* that
    explores as fork branches, plus a weekly *refiner* that promotes the
    strongest draft to a ready-for-review PR (crons off — drive them with
    `remyxai outrider trigger` or your own dispatcher). Any provider works —
    anthropic, zai (Z.ai), or moonshot (Moonshot AI), all on equal footing. One `--provider` / `--model` applies to both tiers;
    `--drafter-*` / `--refiner-*` tune a single tier; unset, a tier follows
    your connected provider. Pass `--single-tier` for the plain single-file
    workflow instead.

    Every tier needs an API key in the repo or its first run dies on auth in
    under a second. The engine pushes the provider you connected on
    engine.remyx.ai/integrations; for any *other* provider a tier names, init
    pushes the key from this shell (ANTHROPIC_API_KEY / ZAI_API_KEY /
    MOONSHOT_API_KEY, via `gh`). A tier with no key either way stops the
    command before anything is provisioned — override with --skip-key-check.

    --github-secrets-only narrows where those keys live to one place: the
    repo's GitHub Actions secrets, which is where the run reads the key and
    the only place it is needed. Each key is encrypted on this machine
    against that repo's own Actions public key, so what reaches Remyx is
    ciphertext it cannot decrypt — not "deleted after", but never readable,
    because only GitHub holds the private half. Nothing is connected to your
    Remyx account and `gh` isn't needed. Run tracking is unaffected: every
    run authenticates to the engine with REMYX_API_KEY, and that is what
    records it. The model key is decrypted only inside the ephemeral runner.

    Requires: the Remyx GitHub App installed on the repo (the command
    surfaces the install link if it isn't) and a connected model provider —
    connect one once on engine.remyx.ai/integrations and the CLI uses it
    automatically. (--anthropic-key / ANTHROPIC_API_KEY is only a one-time
    inline shortcut if you haven't connected a provider there yet.)

    Provisioning is idempotent: on an already-installed repo it reports
    "already enabled" and leaves the workflows alone. Pass --force to change
    the tier config of a live install.

    Examples:

      # Two-tier (default), using your connected provider:
      remyxai outrider init --repo remyxai/RepoRanger --auto-interest

      # Two-tier with one provider for both tiers (any of the three):
      remyxai outrider init --repo owner/name --auto-interest --provider moonshot

      # Two-tier mixing providers per tier (cheap drafter + capable refiner):
      remyxai outrider init --repo owner/name --auto-interest \\
        --drafter-provider zai --drafter-model glm-5.2 \\
        --refiner-provider anthropic

      # Plain single-file workflow:
      remyxai outrider init --repo owner/name --interest <uuid> --single-tier

      # Key lives only in the repo's GitHub secrets; Remyx keeps no copy:
      remyxai outrider init --repo owner/name --auto-interest \
        --github-secrets-only

      # Change the tier config of a repo that's already set up:
      remyxai outrider init --repo owner/name --interest <uuid> \\
        --refiner-provider moonshot --refiner-model kimi-k3 --force

      remyxai outrider init --bulk-repos repos.tsv --mode review --yes
    """
    if bulk_repos:
        if repo or interest_id or auto_interest:
            raise click.UsageError(
                "--bulk-repos is mutually exclusive with "
                "--repo / --interest / --auto-interest."
            )
        rows = _parse_bulk_repos_tsv(bulk_repos)
        _run_bulk(
            handle_outrider_init,
            rows,
            common_kwargs=dict(
                auto_interest=False,
                mode=mode,
                anthropic_key=anthropic_key,
                single_tier=single_tier,
                provider=provider,
                model=model,
                drafter_provider=drafter_provider,
                drafter_model=drafter_model,
                refiner_provider=refiner_provider,
                refiner_model=refiner_model,
                force=force,
                skip_key_check=skip_key_check,
                byok=byok,
                agent=agent,
                skip_confirm=skip_confirm,
                dry_run=dry_run,
                no_wait=no_wait,
            ),
            pace_s=pace_s,
        )
        return
    handle_outrider_init(
        repo=repo,
        interest_id=interest_id,
        auto_interest=auto_interest,
        mode=mode,
        anthropic_key=anthropic_key,
        single_tier=single_tier,
        provider=provider,
        model=model,
        drafter_provider=drafter_provider,
        drafter_model=drafter_model,
        refiner_provider=refiner_provider,
        refiner_model=refiner_model,
        force=force,
        skip_key_check=skip_key_check,
        byok=byok,
        agent=agent,
        skip_confirm=skip_confirm,
        dry_run=dry_run,
        no_wait=no_wait,
    )


@outrider.command("setup-local")
@click.option("--repo", "repo", default=None,
              help="Target repo as owner/name or a GitHub URL. Defaults to "
                   "the current directory's git remote.")
@click.option("--interest", "-i", "interest_id", default=None,
              help="Remyx ResearchInterest UUID. Get it from engine.remyx.ai.")
@click.option("--auto-interest", is_flag=True, default=False,
              help="Auto-create the ResearchInterest from this repo. Mutually "
                   "exclusive with --interest.")
@click.option("--mode", type=click.Choice(["auto", "review"]),
              default="auto", show_default=True,
              help="auto: open + merge the setup PR + dispatch the first run. "
                   "review: open the setup PR for you to merge.")
@click.option("--anthropic-key", "anthropic_key", default=None,
              help="Anthropic API key to set as the ANTHROPIC_API_KEY repo "
                   "secret. Falls back to $ANTHROPIC_API_KEY, then prompts.")
@click.option("--no-cron", "no_cron", is_flag=True, default=False,
              help=(
                  "Render the workflow with the scheduled cron commented "
                  "out. Manual `workflow_dispatch` / `remyxai outrider "
                  "trigger` only. Re-enable later by uncommenting the "
                  "schedule block."
              ))
@click.option("--no-cocoindex", "no_cocoindex", is_flag=True, default=False,
              help=(
                  "Turn off cocoindex-code AST search for this install "
                  "(sets the action's `enable-cocoindex` to false). Default "
                  "is on — AST-based code search grounds the selection "
                  "agent's call-site claims on real paths. The action "
                  "installs it where the selected agent can reach it. See "
                  "outrider's docs/environments.md for the rationale."
              ))
@click.option("--two-tier", "two_tier", is_flag=True, default=False,
              help=(
                  "Install the two-tier drafter/refiner setup (recommended "
                  "default for repos where continuous exploration + weekly "
                  "promotion is wanted). Writes outrider-daily.yml (drafter, "
                  "Anthropic Haiku 4.5, publish=branch, daily cron) and "
                  "outrider-weekly-refine.yml (refiner orchestrator, weekly "
                  "cron, picks candidate + generates gap analysis via Sonnet "
                  "4.6 + dispatches Opus refinement) alongside a manual-"
                  "dispatch outrider.yml. Templates are fetched from "
                  "remyxai/outrider@v1 at install time. See remyxai/outrider "
                  "docs/customization.md §5 for the design rationale."
              ))
@click.option("--drafter-model", "drafter_model", default=None,
              help=(
                  "Optional model for the two-tier drafter (outrider-daily.yml). "
                  "e.g. glm-5.2, claude-sonnet-4-6. A GLM model routes the stage "
                  "at z.ai (needs a ZAI_API_KEY). Omit to keep the single-provider "
                  "default (Haiku 4.5). Requires --two-tier."
              ))
@click.option("--refiner-model", "refiner_model", default=None,
              help=(
                  "Optional model for the two-tier refiner's gap-analysis call "
                  "(outrider-weekly-refine.yml). GLM routes at z.ai. Omit for the "
                  "default (Sonnet 4.6). Requires --two-tier."
              ))
@click.option("--refine-model", "refine_model", default=None,
              help=(
                  "Optional model the refiner dispatches for the final refinement "
                  "run. GLM routes at z.ai (via the runner's provider mapping). "
                  "Omit for the default (Opus 4.8). Requires --two-tier."
              ))
@click.option("--zai-key", "zai_key", default=None,
              help=(
                  "z.ai GLM Coding Plan API key, set as the ZAI_API_KEY repo "
                  "secret. Only needed when a --*-model selects a GLM model; "
                  "falls back to $ZAI_API_KEY / $Z_AI_KEY, else prompts."
              ))
@click.option("--agent", "agent",
              type=click.Choice(AGENT_CHOICES),
              default="claude", show_default=True,
              help=(
                  "Which coding-agent CLI the generated workflow runs by "
                  "default. A separate axis from --backend, which picks the "
                  "model. Sets the `agent` workflow_dispatch input's default; "
                  "the workflow can still dispatch another agent at run time, "
                  "provided that agent's credential is set on the repo. "
                  "setup-local writes only the selected backend's secret — "
                  "add another backend's with `remyxai outrider "
                  "set-provider-secret`. Most agents read no credential of "
                  "their own: the action derives theirs from the provider's "
                  "key, and a repo secret named for the agent would shadow "
                  "it. A native router is the exception — its own key IS the "
                  "credential — so `gh secret set BACKBOARD_API_KEY`."
              ))
@click.option("--model", "model", default=None,
              help=(
                  "Model id the install runs by default, from the provider "
                  "you picked (e.g. gpt-5.4-mini on openai, glm-5.3 on zai). "
                  "Becomes the `model` workflow_dispatch input's default, so "
                  "a dispatch can still override it. Empty lets the agent "
                  "choose its own default, which some providers do not "
                  "recognise — the install says so when that applies."
              ))
@click.option("--backend", "backend",
              type=click.Choice(TWO_TIER_BACKEND_CHOICES),
              default=None,
              help=(
                  "Which model backend the single-file setup routes at by "
                  "default — on either API family, since the agent axis "
                  "decides which one is spoken. Selects the workflow_dispatch "
                  "`provider` input's default and the secret setup-local "
                  "prompts for (only the selected backend's secret is written; "
                  "add others via `gh secret set` for per-dispatch switching). "
                  "The generated workflow can still dispatch other backends "
                  "at run time. Scoped to single-file setup — --two-tier "
                  "rejects a non-anthropic value (use --drafter-model etc. "
                  "for per-stage routing there)."
              ))
@click.option("--bulk-repos", "bulk_repos", type=click.Path(), default=None,
              help=(
                  "Path to a TSV mapping repos to ResearchInterest UUIDs "
                  "(\"owner/name<TAB>uuid\"). Loops `setup-local` over each "
                  "row sequentially. Mutually exclusive with --repo / "
                  "--interest / --auto-interest."
              ))
@click.option("--pace", "pace_s", type=int, default=3, show_default=True,
              help="Seconds to wait between repos in --bulk-repos mode.")
@click.option("--dry-run", is_flag=True, default=False,
              help="Print the plan + rendered workflow and exit; no changes.")
@click.option("--yes", "-y", "skip_confirm", is_flag=True, default=False,
              help="Skip the confirmation prompt (default is opt-in).")
def outrider_setup_local(
    repo, interest_id, auto_interest, mode, anthropic_key,
    no_cron, no_cocoindex, two_tier, drafter_model, refiner_model, refine_model,
    zai_key, agent, backend, model, bulk_repos, pace_s, dry_run, skip_confirm,
):
    """
    Set up Outrider WITHOUT the Remyx GitHub App.

    For enterprises that can't grant a third-party App yet (e.g. a pending
    security review). Uses your own authenticated `gh` CLI to set the repo
    secrets, write the workflow, and open (in auto mode, merge) the setup
    PR — no Remyx App, nothing new to security-review. The only Remyx
    dependency is the REMYX_API_KEY the workflow uses at runtime.

    The running Action opens its PRs with the repo's built-in GITHUB_TOKEN;
    the command enables the repo's "Actions can create PRs" setting for that.

    Requires: an authenticated `gh` (run `gh auth login`, or set $GITHUB_TOKEN
    with repo + workflow scopes) and admin on the target repo.

    Examples:

      remyxai outrider setup-local --repo owner/name --auto-interest

      remyxai outrider setup-local --repo owner/name --interest <uuid> \\
        --mode review

      remyxai outrider setup-local --bulk-repos repos.tsv --mode review --yes \\
        --no-cron
    """
    if bulk_repos:
        if repo or interest_id or auto_interest:
            raise click.UsageError(
                "--bulk-repos is mutually exclusive with "
                "--repo / --interest / --auto-interest."
            )
        rows = _parse_bulk_repos_tsv(bulk_repos)
        _run_bulk(
            handle_outrider_setup_local,
            rows,
            common_kwargs=dict(
                auto_interest=False,
                mode=mode,
                anthropic_key=anthropic_key,
                skip_confirm=skip_confirm,
                dry_run=dry_run,
                no_cron=no_cron,
                no_cocoindex=no_cocoindex,
                two_tier=two_tier,
                drafter_model=drafter_model,
                refiner_model=refiner_model,
                refine_model=refine_model,
                zai_key=zai_key,
                backend=backend,
                agent=agent,
                model=model or "",
            ),
            pace_s=pace_s,
        )
        return
    handle_outrider_setup_local(
        repo=repo,
        interest_id=interest_id,
        auto_interest=auto_interest,
        mode=mode,
        anthropic_key=anthropic_key,
        skip_confirm=skip_confirm,
        dry_run=dry_run,
        no_cron=no_cron,
        no_cocoindex=no_cocoindex,
        two_tier=two_tier,
        drafter_model=drafter_model,
        refiner_model=refiner_model,
        refine_model=refine_model,
        zai_key=zai_key,
        backend=backend,
        agent=agent,
        model=model or "",
    )


@outrider.command("trigger")
@click.option("--repo", "repo", default=None,
              help=(
                  "Target repo as owner/name or a GitHub URL. Defaults to "
                  "detecting from the current directory's git remote."
              ))
@click.option("--search-method", "search_method", default=None,
              help=(
                  "Free-text method/technique query (e.g. \"riemannian "
                  "preconditioning LoRA optimizer\"). Runs an engine "
                  "search and implements the top hit. Use for "
                  "exploratory dispatches when you know the method "
                  "family but not the specific arxiv id. For exact "
                  "papers, use --pin-arxiv."
              ))
@click.option("--pin-arxiv", "pin_arxiv", default=None,
              help=(
                  "Exact arxiv_id (e.g. 2402.02347v3). Bypasses selection "
                  "and implements this specific paper. Use for reproducible "
                  "re-runs. Falls back to Remyx's asset lookup if the id "
                  "isn't in the ranker's pool, so any published arxiv paper "
                  "works — not just those the interest surfaces."
              ))
@click.option("--brief", "brief", default=None,
              help=(
                  "A design brief the agent implements directly — inline "
                  "text, or @path to read it from a file (an issue body, a "
                  "hand-written spec). No arXiv anchor: the brief IS the "
                  "spec. Shorthand for `--mode brief` with the brief as the "
                  "run's lead content. Mutually exclusive with --pin-arxiv, "
                  "--search-method, --lead-content and --lead-content-file."
              ))
@click.option("--interest", "-i", "interest_id", default=None,
              help="Override the ResearchInterest UUID for this run.")
@click.option("--ref", "ref", default=None,
              help="Git ref to dispatch on. Defaults to the repo's default "
                   "branch.")
@click.option("--agent", "agent", default=None,
              help=(
                  "Which coding-agent CLI runs the implementation on this "
                  "dispatch (claude, codex, backboard). A separate axis from "
                  "--provider, which picks the model. Unset keeps the "
                  "workflow's own default. Not every agent/provider pair is "
                  "valid; an impossible one is rejected here rather than "
                  "after a dispatch round-trip. Requires the target workflow "
                  "to declare an `agent` input — re-run `outrider init "
                  "--force` (or setup-local) on installs predating it."
              ))
@click.option("--agent-timeout", "--claude-timeout", "agent_timeout",
              type=int, default=None,
              help=(
                  "Wall-clock seconds for each agent phase on this dispatch "
                  "(preflight + implementation share the budget). Unset lets "
                  "the workflow's own default apply. Raise for very large "
                  "monorepos or slower backends. Only Claude Code has a "
                  "round cap, so on codex and backboard this is the ONLY "
                  "spend bound — keep it tight. `--claude-timeout` is the "
                  "old name for this flag and still works."
              ))
@click.option("--provider", "provider", default=None,
              help=(
                  "Route the coding agent at a specific model backend "
                  "for this dispatch (e.g. 'anthropic', 'openai', 'zai', "
                  "'moonshot', 'openrouter'). A separate axis from "
                  "--agent, which picks the agent CLI. Requires the "
                  "target workflow to declare a `provider` workflow_"
                  "dispatch input; if unset, the workflow's own default "
                  "applies."
              ))
@click.option("--model", "model", default=None,
              help=(
                  "Specific model name to request from the provider "
                  "(e.g. 'claude-opus-4-7', 'glm-5.2', 'glm-4.6'). "
                  "Forwarded as the workflow_dispatch `model` input, "
                  "which sets ANTHROPIC_MODEL in the action's env. "
                  "Empty = provider picks its default."
              ))
@click.option("--base-url", "base_url", default=None,
              help=(
                  "Anthropic-compatible endpoint URL to route the coding "
                  "agent at (self-hosted model behind a litellm proxy, "
                  "vLLM Anthropic shim, on-prem gateway, Cloudflare "
                  "Access). Overrides the per-provider default. Requires "
                  "the target workflow to declare a `base-url` "
                  "workflow_dispatch input; older templates need "
                  "`remyxai outrider init` re-run to pick this up."
              ))
@click.option("--publish", "publish", default=None,
              type=click.Choice(["pr", "branch"]),
              help=(
                  "'pr' (default) opens a draft PR / Issue on the target "
                  "repo. 'branch' produces the drafter branch without "
                  "opening a PR — useful for dogfooding a run and "
                  "reviewing the output before deciding what to publish. "
                  "Requires the target workflow to declare a `publish` "
                  "input (all CLI-generated templates do)."
              ))
@click.option("--mode", "mode", default=None,
              help=(
                  "Run mode. 'recommend' (the workflow default) runs the full "
                  "scout→implement flow; 'brief' drafts a PR from the lead "
                  "content alone, with no arXiv anchor (--brief sets this for "
                  "you). Whatever the installed action version supports."
              ))
@click.option("--start-from-ref", "start_from_ref", default=None,
              help=(
                  "Branch the agent BUILDS ON instead of implementing from "
                  "scratch (a drafter branch, or a third party's stalled PR "
                  "branch). Not the same as --ref, which only picks which "
                  "branch the workflow file itself comes from."
              ))
@click.option("--lead-content", "lead_content", default=None,
              help=(
                  "Inline markdown fed to the agent as leading context "
                  "(e.g. a gap analysis). Mutually exclusive with "
                  "--lead-content-file."
              ))
@click.option("--lead-content-file", "lead_content_file",
              type=click.Path(exists=True, dir_okay=False, readable=True),
              default=None,
              help=(
                  "Read the leading context from a file — the usual way to "
                  "pass a written gap analysis. Capped at ~60k chars by "
                  "GitHub's dispatch payload limit."
              ))
@click.option("--staged-synthesis", "staged_synthesis", is_flag=True,
              default=False,
              help=(
                  "Enable the multi-pass staged-synthesis flow (what the "
                  "two-tier refiner turns on for its promotion pass)."
              ))
@click.option("--test-integration-policy", "test_integration_policy",
              default=None,
              help="Override the run's test-integration policy input.")
@click.option("--fidelity-policy", "fidelity_policy", default=None,
              help=(
                  "Pre-PR fidelity gate: block | advisory | off. 'advisory' "
                  "suits a human-vetted warm-start branch that a strict "
                  "full-reference-port audit would wrongly block."
              ))
@click.option("--client-ref", "client_ref", default=None,
              help="Correlation id binding this dispatch request to ITS run "
                   "(the dispatch API returns no run id, so polling "
                   "`gh run list` can select a stale run). Auto-generated "
                   "when omitted; echoed by the run to its outputs and its "
                   "execution-receipt artifact.")
@click.option("--wait", "wait", is_flag=True, default=False,
              help="Wait for the run bound to the client-ref and verify the "
                   "binding from the run's receipt artifact, rejecting "
                   "stale and ambiguous matches by construction.")
@click.option("--wait-minutes", "wait_minutes", default=30, show_default=True,
              type=int, help="How long --wait polls before giving up.")
@click.option("--wait-for-slot", "wait_for_slot", is_flag=True, default=False,
              help=(
                  "If an Outrider run is already pending on the repo, wait for "
                  "it to start instead of dispatching (which would silently "
                  "cancel it — the workflow's concurrency group holds exactly "
                  "one pending run). Use when firing several dispatches at one "
                  "repo."
              ))
def outrider_trigger(repo, search_method, pin_arxiv, brief, interest_id, ref,
                     agent, agent_timeout, provider, model, base_url, mode,
                     publish, start_from_ref, lead_content,
                     lead_content_file, staged_synthesis,
                     test_integration_policy, fidelity_policy,
                     wait_for_slot, client_ref, wait, wait_minutes):
    """
    Dispatch a one-shot Outrider run on a repo via workflow_dispatch.

    Four ways to say what to implement, in ascending order of override:

    \b
    - default (no pin): Remyx ranks candidates from the interest-scoped
      pool + Outrider's audit augments via agentic refine-queries;
      the coding agent picks the best implementation from the ranked pool.
    - --search-method: overrides the ranked pool with an engine search
      on the user-specified query; the top hit gets implemented.
    - --pin-arxiv: exact arxiv paper; bypasses the pool entirely and
      implements THIS specific paper against the target branch.
    - --brief: no paper at all; the design brief you supply (inline or
      @file) is the spec, and the run drafts a PR from it.

    On top of paper selection, the refinement inputs drive a run that builds
    on existing work: --start-from-ref pins the branch to build ON,
    --lead-content-file pipes in a gap analysis, --staged-synthesis turns on
    the multi-pass flow, and --mode / --publish / --fidelity-policy /
    --test-integration-policy select the rest. Inputs the installed workflow
    doesn't declare are dropped with a warning rather than failing the
    dispatch.

    The repo must already have an Outrider workflow installed (see
    `remyxai outrider init` / `setup-local`). Authenticates via your
    local `gh` CLI — no Remyx engine round-trip.

    Examples:

      # Implement a specific paper by arxiv id (exact, reproducible)
      remyxai outrider trigger --repo owner/name --pin-arxiv 2402.02347v3

      # Exploratory: search for a method-family and implement the top hit
      remyxai outrider trigger --repo owner/name \\
        --search-method "riemannian preconditioning LoRA optimizer"

      # From a design brief you wrote — inline, or @path to a file
      remyxai outrider trigger --repo owner/name \\
        --brief "add exponential backoff to the HTTP client"
      remyxai outrider trigger --repo owner/name --brief @design.md

      # Route at z.ai's GLM for this dispatch (Anthropic is the
      # workflow's default; this overrides for one run)
      remyxai outrider trigger --repo owner/name \\
        --pin-arxiv 2402.02347v3 --provider zai --model glm-5.3

      # Switch the coding agent too — a separate axis from the model
      remyxai outrider trigger --repo owner/name \\
        --pin-arxiv 2402.02347v3 \\
        --agent codex --provider openai --model gpt-5.4-mini

      # Bump the implementation timeout for a very large monorepo
      remyxai outrider trigger --repo owner/name \\
        --pin-arxiv 2402.02347v3 --agent-timeout 1800

      # Refine an existing branch: build on it, with a gap analysis as
      # leading context (the second-pass / promotion shape)
      remyxai outrider trigger --repo owner/name \\
        --start-from-ref outrider/deim-draft \\
        --lead-content-file gap-analysis.md --staged-synthesis \\
        --fidelity-policy advisory

      # Serialize a batch of dispatches at one repo
      remyxai outrider trigger --repo owner/name --pin-arxiv 2402.02347v3 \\
        --wait-for-slot

      # Plain trigger — let the normal selection pass run
      remyxai outrider trigger --repo owner/name
    """
    handle_outrider_trigger(
        repo=repo,
        search_method=search_method,
        pin_arxiv=pin_arxiv,
        brief=brief,
        interest_id=interest_id,
        ref=ref,
        agent=agent,
        agent_timeout=agent_timeout,
        provider=provider,
        model=model,
        base_url=base_url,
        mode=mode,
        publish=publish,
        start_from_ref=start_from_ref,
        lead_content=lead_content,
        lead_content_file=lead_content_file,
        staged_synthesis=staged_synthesis,
        test_integration_policy=test_integration_policy,
        fidelity_policy=fidelity_policy,
        wait_for_slot=wait_for_slot,
        client_ref=client_ref, wait=wait, wait_minutes=wait_minutes,
    )


@outrider.command("bind")
@click.option("--repo", "repo", default=None,
              help="Target repo (owner/name). Defaults to the cwd's git remote.")
@click.option("--client-ref", "client_ref", required=True,
              help="The correlation id printed by the original trigger.")
@click.option("--since", "since", default=None,
              help="Dispatch instant, ISO-8601 Z (default: last 24h).")
@click.option("--wait-minutes", "wait_minutes", default=30, show_default=True,
              type=int, help="How long to poll before giving up.")
def outrider_bind(repo, client_ref, since, wait_minutes):
    """Bind a PRIOR dispatch to its run — read-only, never dispatches.

    Recovery path for `trigger --wait` timeouts and for bindings of
    dispatches made before --wait existed. Polls the run bound to the
    client-ref (identity-checked: ref + GitHub run id + attempt) and
    prints the receipt's verdict.
    """
    handle_outrider_bind(repo=repo, client_ref=client_ref, since=since,
                         wait_minutes=wait_minutes)


@outrider.command("preflight")
@click.option("--repo", "repo", required=True,
              help="Target repo (owner/name).")
@click.option("--ref", "ref", required=True,
              help="Branch or tag NAME (what the dispatch API accepts) or a "
                   "40-hex SHA (resolved and compared against --expect-sha).")
@click.option("--expect-sha", "expect_sha", default=None,
              help="The plan's pinned commit — verified against the "
                   "resolved ref so a drifted fork cannot silently "
                   "become the dispatch base.")
@click.option("--agent-timeout", "--claude-timeout", "agent_timeout",
              type=int, default=None,
              help="The authorized wall-clock SECONDS per agent phase. "
                   "Verifies the workflow DECLARES and FORWARDS the "
                   "timeout input — a declared input that never reaches "
                   "the action is a fail, not a pass.")
@click.option("--provider", "provider", default=None,
              help="Provider to pair-check against the installed agent.")
@click.option("--model", "model", default=None,
              help="Model for the provider pair check.")
def outrider_preflight(repo, ref, expect_sha, agent_timeout, provider, model):
    """Verified, NON-SPENDING checks before an authorized dispatch.

    Closes the gap the W#4 containment exposed: accepting a dispatch
    input is not proof the authorized constraint survives the handoff.
    Checks timeout units/range, resolves the dispatch ref to its commit
    (verifying a pinned base), and verifies the installed workflow
    actually forwards the requested timeout to the action. Fails closed:
    unverifiable is a failure.
    """
    handle_outrider_preflight(repo=repo, ref=ref, expect_sha=expect_sha,
                              agent_timeout=agent_timeout, provider=provider,
                              model=model)


@outrider.command("set-provider-secret")
@click.option("--repo", "repo", default=None,
              help="Target repo (owner/name). Defaults to the cwd's git remote.")
@click.option("--provider", "provider", required=True,
              type=click.Choice(SECRET_PROVIDER_CHOICES),
              help=(
                  "Which provider's API key this is for. Selects the secret "
                  "name by the <VENDOR>_API_KEY convention — anthropic→"
                  "ANTHROPIC_API_KEY, zai→ZAI_API_KEY, and so on. Covers "
                  "every provider the action understands, which is wider "
                  "than the set `init` can provision through the engine."
              ))
@click.option("--key-from", "key_from", required=True,
              type=click.Path(exists=True, dir_okay=False, readable=True),
              help=(
                  "Path to a file containing the API key (and nothing else). "
                  "Use file input rather than stdin or --body to avoid the "
                  "`gh secret set --body -` truncation trap."
              ))
def outrider_set_provider_secret(repo, provider, key_from):
    """
    Set the per-provider API-key secret on a target repo, safely.

    Wraps `gh secret set` with the operational pitfalls handled:
    reads the value from a file (never argv, never literal `--body -`
    with disconnected stdin), strips one trailing newline, validates
    length, refuses the literal "-" placeholder, and uses the
    stdin-piped form of `gh secret set` so the value never appears
    in process arguments.

    Examples:

      # Anthropic key for a fresh fork (rotation or initial setup
      # outside the `outrider setup-local` flow)
      remyxai outrider set-provider-secret \\
        --repo your-fork/repo --provider anthropic \\
        --key-from ~/anthropic-key

      # z.ai key for A/B-testing GLM models on the same repo
      remyxai outrider set-provider-secret \\
        --repo your-fork/repo --provider zai \\
        --key-from ~/zai-key

      # Moonshot key (e.g. a two-tier refiner pointed at kimi-k3)
      remyxai outrider set-provider-secret \\
        --repo your-fork/repo --provider moonshot \\
        --key-from ~/moonshot-key

    The matching workflow_dispatch input on the repo's outrider.yml
    routes a dispatch with `--provider zai --model glm-5.3` at the
    configured z.ai endpoint; the action resolves the credential,
    endpoint and auth header style for the (agent, provider) pair, so
    the same secret works whichever agent the dispatch selects.
    """
    handle_set_provider_secret(repo=repo, provider=provider, key_from=key_from)


if __name__ == "__main__":
    cli()
