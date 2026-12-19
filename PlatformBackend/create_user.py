import argparse
import getpass

from sqlalchemy import select

from database import Base, SessionLocal, User, engine
from security import hash_password


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision a HumanForYou local user.")
    parser.add_argument("--email", required=True, help="Account email address")
    parser.add_argument("--name", required=True, help="Display name")
    parser.add_argument("--role", choices=("sales", "hr", "admin"), required=True)
    args = parser.parse_args()

    password = getpass.getpass("Password (minimum 12 characters): ")
    if len(password) < 12:
        parser.error("Password must contain at least 12 characters")
    confirmation = getpass.getpass("Confirm password: ")
    if password != confirmation:
        parser.error("Passwords do not match")

    Base.metadata.create_all(bind=engine)
    email = args.email.strip().lower()
    with SessionLocal() as db:
        if db.scalar(select(User).where(User.email == email)) is not None:
            parser.error(f"An account already exists for {email}")
        db.add(
            User(
                email=email,
                display_name=args.name.strip(),
                password_hash=hash_password(password),
                role=args.role,
            )
        )
        db.commit()
    print(f"Created {args.role} account for {email}.")


if __name__ == "__main__":
    main()
