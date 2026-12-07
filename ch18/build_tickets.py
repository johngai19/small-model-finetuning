"""Chapter 18 - build the customer-service ticket corpus.

Two tasks share one corpus of synthetic but schema-fixed tickets:
  classify: ticket text -> {"category": ..., "priority": ...}
  reply:    ticket text + category -> {"reply": ...} (template-bound reply)
The generator is fully deterministic (seeded); every reply is assembled
from the ticket's own slots so the gold answer is checkable field by field.
Output: data/{classify,reply}_{train,valid,eval}.jsonl + data/stats.json
in the same {"messages": [...], "target": {...}} shape as ch02.
"""
import json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEED = 20261207

CATEGORIES = {
    "billing": {
        "label": "账单与发票",
        "issues": ["发票抬头写错了", "重复扣款", "退款一直没有到账", "账单金额和合同不一致", "需要补开增值税发票"],
        "slots": ["订单号", "金额", "月份"],
        "reply": "您好，关于您反馈的{issue}问题，我们已记录并转交财务专员处理。核对订单号{order}后，将在三个工作日内给出处理结果，请您留意站内消息。",
    },
    "delivery": {
        "label": "物流与配送",
        "issues": ["包裹显示已签收但没有收到", "物流三天没有更新", "收到的商品有破损", "地址填错需要修改", "预约的配送时间没有人上门"],
        "slots": ["运单号", "下单日期"],
        "reply": "您好，关于您反馈的{issue}问题，我们已联系承运方核查运单号{waybill}的轨迹，核查结果将在二十四小时内同步给您，如确认丢件将立即补发。",
    },
    "account": {
        "label": "账户与登录",
        "issues": ["密码重置链接过期", "账号被锁定", "换绑手机号失败", "登录时提示设备异常", "子账号权限不足"],
        "slots": ["账号", "注册邮箱"],
        "reply": "您好，关于您反馈的{issue}问题，请先确认账号{account}的注册邮箱可以正常收信，我们已发送新的验证链接，链接有效期为三十分钟，超时后请重新申请。",
    },
    "product": {
        "label": "产品使用",
        "issues": ["导出功能报错", "批量导入一直卡住", "报表数据和明细对不上", "移动端页面显示错位", "接口调用返回空结果"],
        "slots": ["功能模块", "版本号"],
        "reply": "您好，关于您反馈的{issue}问题，我们已将复现信息提交给产品支持组，建议您先升级到最新版本{version}再试一次，如问题仍在请把报错截图发到本工单中。",
    },
    "aftersale": {
        "label": "售后与退换",
        "issues": ["申请退货后无人审核", "换货商品一直没有发出", "保修期内维修要收费", "退款金额少了一部分", "退货运费由谁承担不清楚"],
        "slots": ["订单号", "购买日期"],
        "reply": "您好，关于您反馈的{issue}问题，您的订单{order}仍在售后政策覆盖范围内，我们已加急审核，审核通过后系统会自动生成退货面单，请按面单地址寄回。",
    },
}
PRIORITIES = ["P1", "P2", "P3"]
URGENT_WORDS = ["无法使用", "已经停工", "涉及金额较大", "领导在催", "今天必须解决"]
NORMAL_WORDS = ["不着急", "方便的时候看一下", "先了解一下", "有空再处理"]


def make_ticket(rng, idx):
    cat = rng.choice(list(CATEGORIES))
    spec = CATEGORIES[cat]
    issue = rng.choice(spec["issues"])
    order = f"SO{20260000 + idx}"
    waybill = f"SF{8800000000 + idx}"
    account = f"user{1000 + idx}"
    version = rng.choice(["4.2.1", "4.2.3", "4.3.0", "5.0.2"])
    tone = rng.random()
    if tone < 0.3:
        priority, extra = "P1", rng.choice(URGENT_WORDS)
    elif tone < 0.45:
        priority, extra = "P3", rng.choice(NORMAL_WORDS)
    else:
        priority, extra = "P2", ""
    text = f"工单编号 TK-{idx:04d}。问题类别自述 {spec['label']}。{issue}，订单号是{order}，运单号是{waybill}，账号是{account}，当前版本{version}。"
    if extra:
        text += f"补充说明 {extra}。"
    return cat, priority, text, {"issue": issue, "order": order, "waybill": waybill, "account": account, "version": version}


def main():
    rng = random.Random(SEED)
    DATA.mkdir(parents=True, exist_ok=True)
    classify_rows, reply_rows = [], []
    for idx in range(600):
        cat, priority, text, slots = make_ticket(rng, idx)
        classify_rows.append({
            "messages": [
                {"role": "system", "content": "你是客服工单分类器。阅读工单内容，只输出 JSON，字段为 category 和 priority。category 取 billing、delivery、account、product、aftersale 之一，priority 取 P1、P2、P3 之一。"},
                {"role": "user", "content": text},
                {"role": "assistant", "content": json.dumps({"category": cat, "priority": priority}, ensure_ascii=False)},
            ],
            "target": {"category": cat, "priority": priority},
        })
        reply = CATEGORIES[cat]["reply"].format(**slots)
        reply_rows.append({
            "messages": [
                {"role": "system", "content": "你是客服回复助手。根据工单内容和已经确定的类别，只输出 JSON，字段为 reply，内容为给客户的回复正文。"},
                {"role": "user", "content": f"类别 {cat}。{text}"},
                {"role": "assistant", "content": json.dumps({"reply": reply}, ensure_ascii=False)},
            ],
            "target": {"reply": reply},
        })
    def split(rows):
        return rows[:440], rows[440:520], rows[520:]
    stats = {}
    for name, rows in (("classify", classify_rows), ("reply", reply_rows)):
        tr, va, ev = split(rows)
        for tag, part in (("train", tr), ("valid", va), ("eval", ev)):
            with open(DATA / f"{name}_{tag}.jsonl", "w", encoding="utf-8") as f:
                for r in part:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[name] = {"train": len(tr), "valid": len(va), "eval": len(ev)}
    mixed = classify_rows[:440] + reply_rows[:440]
    rng.shuffle(mixed)
    with open(DATA / "mixed_train.jsonl", "w", encoding="utf-8") as f:
        for r in mixed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["mixed_train"] = len(mixed)
    (DATA / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
