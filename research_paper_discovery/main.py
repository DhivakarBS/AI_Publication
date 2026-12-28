
from discovery.paper_discovery import discover_papers, display_papers

TARGET_PAPERS = 30


def get_year_input(message):

    value = input(message).strip()

    if not value:
        return None

    try:
        year = int(value)

        if year < 1900 or year > 2026:
            print("Enter a year between 1900 and 2026.")
            return get_year_input(message)

        return year

    except ValueError:
        print("Invalid year. Please enter a number.")
        return get_year_input(message)


def main():

    print("=" * 60)
    print("RESEARCH PAPER DISCOVERY SYSTEM")
    print("=" * 60)

    print("Target collection size:", TARGET_PAPERS)

    topic = input("\nEnter research topic: ").strip()

    if not topic:
        topic = "machine learning"
        print("Using default topic: machine learning")

    start_year = get_year_input(
        "\nEnter start year (press Enter to skip): "
    )

    end_year = get_year_input(
        "Enter end year (press Enter to skip): "
    )

    if (
        start_year is not None
        and end_year is not None
        and start_year > end_year
    ):
        print("Start year cannot be greater than end year.")
        return

    oa_choice = input(
        "Open Access papers only? (yes/no, default: no): "
    ).strip().lower()

    if oa_choice not in ["", "yes", "no"]:
        print("Invalid choice. Using default: no")
        oa_choice = "no"

    open_access_only = oa_choice == "yes"

    papers = discover_papers(
        topic=topic,
        limit=TARGET_PAPERS,
        start_year=start_year,
        end_year=end_year,
        open_access_only=open_access_only
    )

    print("\nDisplaying discovered papers...")

    display_papers(papers)

    print("\n" + "=" * 60)
    print("FINAL DISCOVERY RESULT")
    print("=" * 60)

    print("Target papers:", TARGET_PAPERS)
    print("Unique papers collected:", len(papers))

    if len(papers) < TARGET_PAPERS:
        print(
            f"The system collected fewer than {TARGET_PAPERS} unique papers. "
            "This may be due to available results or filtering."
        )


if __name__ == "__main__":
    main()

