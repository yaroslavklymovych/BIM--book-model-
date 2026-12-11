import getpass, string

alphabet = string.ascii_lowercase + " "
text = getpass.getpass("A friend enters text (so the player can't see it): ").lower()
text = "".join(c for c in text if c in alphabet)

shown = ""
attempts = []
for correct in text:
    print(f"\nText: '{shown}'")
    n = 0
    while True:
        guess = input("Next symbol (space = ' '): ")[:1]
        n += 1
        if guess == correct:
            break
        print("No")
    attempts.append(n)
    shown += correct

first = sum(1 for a in attempts if a == 1)
print(f"\nSymbols: {len(text)}")
print(f"First try: {first} ({first / len(text):.0%})")
print(f"Mean of guesses per symbol: {sum(attempts) / len(attempts):.2f}")