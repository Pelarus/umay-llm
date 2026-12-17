from ekle import *
class Reject:
    def search(self,s):
        low=s.lower()
        return any(x in low for x in ("youtube","youtu.be","yodas","<|","�","\x00","@")) or re.search(r"(?<!\d)(?:\+?90|0)?5\d{2}[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)|\b[1-9]\d{10}\b",s)
if __name__=="__main__":
    d.bad=Reject()
    d.out=Path("aday")
    d.out.mkdir(exist_ok=True)
    seen=initial()
    seen.update(bytes.fromhex(line.strip()) for line in open("../v05/ek04/ek1.hash"))
    write("web",web(),seen,310000000,"web")
