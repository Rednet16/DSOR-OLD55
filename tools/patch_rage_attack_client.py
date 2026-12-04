"""Disable local cast-time rage prediction in an R225 client content copy."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3


def patch_client(database: Path):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
        skill = "warrior_angrystrike_default"
        talent = "warrior_angrystrike_talent1"
        gain, = db.execute("SELECT ResourceGain FROM _Template_Skill WHERE Id=?", (skill,)).fetchone()
        modifiers, = db.execute("SELECT StartModifiers FROM _Template_StatusEffect WHERE Id=?", (talent,)).fetchone()
        rule = "ResourceGain:0.02,absolute,angrystrike;"
        if gain != 0 or modifiers:
            if abs(gain - 0.08) > 0.00001 or modifiers != rule:
                raise ValueError("Unexpected Rage Attack content revision")
            db.execute("UPDATE _Template_Skill SET ResourceGain=0 WHERE Id=?", (skill,))
            db.execute("UPDATE _Template_StatusEffect SET StartModifiers='' WHERE Id=?", (talent,))
        swing = "warrior_mightyswing_default"
        gain, = db.execute("SELECT ResourceGain FROM _Template_Skill WHERE Id=?", (swing,)).fetchone()
        if gain != 0:
            if abs(gain - 0.05) > 0.00001:
                raise ValueError("Unexpected Rageful Swing content revision")
            db.execute("UPDATE _Template_Skill SET ResourceGain=0 WHERE Id=?", (swing,))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client_database", type=Path)
    patch_client(parser.parse_args().client_database)
