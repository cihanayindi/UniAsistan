"""add message feedbacks

Revision ID: d5e6f7a8b9c0
Revises: c3d4e5f6a7b8
Create Date: 2026-04-25 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'd5e6f7a8b9c0'
down_revision: Union[str, None] = 'c3d4e5f6a7b8'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(sa.text("""
        DO $$ BEGIN
            CREATE TYPE feedbackrating AS ENUM ('thumbs_up', 'thumbs_down');
        EXCEPTION WHEN duplicate_object THEN NULL; END $$
    """))
    op.execute(sa.text("""
        DO $$ BEGIN
            CREATE TYPE feedbackreason AS ENUM
                ('too_short', 'irrelevant', 'incorrect_or_incomplete', 'hard_to_understand');
        EXCEPTION WHEN duplicate_object THEN NULL; END $$
    """))
    op.execute(sa.text("""
        CREATE TABLE IF NOT EXISTS message_feedbacks (
            id          SERIAL PRIMARY KEY,
            message_id  INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
            user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            rating      feedbackrating NOT NULL,
            reason      feedbackreason,
            created_at  TIMESTAMPTZ NOT NULL,
            CONSTRAINT uq_message_feedbacks_msg_user UNIQUE (message_id, user_id)
        )
    """))
    op.execute(sa.text(
        "CREATE INDEX IF NOT EXISTS ix_message_feedbacks_id ON message_feedbacks (id)"
    ))
    op.execute(sa.text(
        "CREATE INDEX IF NOT EXISTS ix_message_feedbacks_message_id ON message_feedbacks (message_id)"
    ))
    op.execute(sa.text(
        "CREATE INDEX IF NOT EXISTS ix_message_feedbacks_user_id ON message_feedbacks (user_id)"
    ))


def downgrade() -> None:
    op.drop_index('ix_message_feedbacks_user_id', table_name='message_feedbacks')
    op.drop_index('ix_message_feedbacks_message_id', table_name='message_feedbacks')
    op.drop_index('ix_message_feedbacks_id', table_name='message_feedbacks')
    op.drop_table('message_feedbacks')
    op.execute(sa.text('DROP TYPE IF EXISTS feedbackreason'))
    op.execute(sa.text('DROP TYPE IF EXISTS feedbackrating'))
