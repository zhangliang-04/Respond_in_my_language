from examples.language_utils import FLORES101_CONVERT, language_names, one_shot_sentences

MT_SYSTEM_PROMPT = """You are a machine translation system that translates sentences from {src_lang} to {tgt_lang}. You just respond with the translation, without any additional comments."""
TEMPLATE_0 = "{src_sent}\n\nTranslate to {tgt_lang}"
TEMPLATE_1 = "{src_sent}\n\nCould you please translate this to {tgt_lang}?"
TEMPLATE_2 = "{src_sent}\n\nTranslate this to {tgt_lang}?"
TEMPLATE_3 = "Translate to {tgt_lang}:\n\n{src_sent}"
TEMPLATE_4 = "Translate the following sentence to {tgt_lang}:\n{src_sent}"
TEMPLATE_5 = "How is \"{src_sent}\" said in {tgt_lang}?"
TEMPLATE_6 = "Translate \"{src_sent}\" to {tgt_lang}?"

Multilingual_SYSTEM_PROMPT = {
    "fr": """Vous êtes un système de traduction automatique qui peut traduire des phrases de {src_lang} à {tgt_lang}. Il vous suffit de répondre à la traduction sans autre commentaire.""",
    "es": """Eres un sistema de traducción automática que traduce frases de {src_lang} a {tgt_lang}. Solo tienes que responder con la traducción, sin ningún comentario adicional.""",
    "pt": """Você é um sistema de tradução automática que traduz frases de {src_lang} para {tgt_lang}. Você só precisa responder com a tradução, sem nenhum comentário adicional.""",
    "vi": """Bạn là một hệ thống dịch máy có thể dịch các câu từ {src_lang} sang {tgt_lang}. Bạn chỉ cần trả lời bằng bản dịch, không có bất kỳ bình luận nào khác.""",
    "ja": """あなたは、文を {src_lang} から {tgt_lang} に翻訳する機械翻訳システムです。追加のコメントなしで、翻訳を返信するだけです。""",
    "ar": """أنت نظام ترجمة آلي يترجم الجمل من {src_lang} إلى {tgt_lang}. ما عليك سوى الرد بالترجمة، دون أي تعليقات إضافية.""",
    "sv": """Du är ett maskinöversättningssystem som översätter meningar från {src_lang} till {tgt_lang}. Du svarar bara med översättningen, utan några ytterligare kommentarer.""",
    "ko": """귀하는 {src_lang}의 문장을 {tgt_lang}으로 번역하는 기계 번역 시스템입니다. 추가 설명 없이 번역만으로 응답하시면 됩니다.""",
    "de": """Sie sind ein maschinelles Übersetzungssystem, das Sätze von {src_lang} nach {tgt_lang} übersetzt. Sie antworten einfach mit der Übersetzung, ohne weitere Kommentare.""",
    "zh": """你是一个机器翻译系统，可以将 {src_lang} 的句子翻译成 {tgt_lang}。您只需用翻译回复，无需任何其他评论。""",
}

class Llama2PromptTemplate:
    """
    Manages the conversation with a LLaMa chat model.

    Source: https://github.com/samrawal/llama2_chat_templater
    (c) Sam Rawal
    """

    def __init__(self, system_prompt=None):
        self.system_prompt = system_prompt
        self.user_messages = []
        self.model_replies = []

    def add_user_message(self, message: str, return_prompt=True):
        self.user_messages.append(message)
        if return_prompt:
            return self.build_prompt()

    def add_model_reply(self, reply: str, includes_history=True, return_reply=True):
        reply_ = reply.replace(self.build_prompt(), "") if includes_history else reply
        self.model_replies.append(reply_)
        if len(self.user_messages) != len(self.model_replies):
            raise ValueError(
                "Number of user messages does not equal number of system replies."
            )
        if return_reply:
            return reply_

    def get_user_messages(self, strip=True):
        return [x.strip() for x in self.user_messages] if strip else self.user_messages

    def get_model_replies(self, strip=True):
        return [x.strip() for x in self.model_replies] if strip else self.model_replies

    def build_prompt(self):
        if len(self.user_messages) != len(self.model_replies) + 1:
            raise ValueError(
                "Error: Expected len(user_messages) = len(model_replies) + 1. Add a new user message!"
            )

        if self.system_prompt is not None:
            SYS = f"[INST] <<SYS>>\n{self.system_prompt}\n<</SYS>>"
        else:
            SYS = ""

        CONVO = ""
        # Hf tokenizer automatically add <s>, so we don't need to add it in this codebase
        # SYS = "<s>" + SYS
        for i in range(len(self.user_messages) - 1):
            user_message, model_reply = self.user_messages[i], self.model_replies[i]
            conversation_ = f"{user_message} [/INST] {model_reply} </s>"
            if i != 0:
                conversation_ = "[INST] " + conversation_
            CONVO += conversation_

        CONVO += f"[INST] {self.user_messages[-1]} [/INST]"

        return SYS + CONVO

def _lang_code_to_name(lang_code: str) -> str:
    lang_code3 = FLORES101_CONVERT.get(lang_code, lang_code)
    return language_names[lang_code3]


def get_mt_prompt(src_sent, src_lang, tgt_lang, one_shot=False, system_prompt=MT_SYSTEM_PROMPT, message_template=TEMPLATE_0):

    system_prompt = system_prompt.format(
        src_lang=_lang_code_to_name(src_lang),
        tgt_lang=_lang_code_to_name(tgt_lang),
    )
    if one_shot:
        system_prompt += "\n\nExample instruction:\n{instruction}\n\nExample response:\nSure, here's the translation:\n{response}".format(
            instruction=message_template.format(
                src_lang=_lang_code_to_name(src_lang),
                tgt_lang=_lang_code_to_name(tgt_lang),
                src_sent=one_shot_sentences[FLORES101_CONVERT.get(src_lang, src_lang)],
            ),
            response=one_shot_sentences[FLORES101_CONVERT.get(tgt_lang, tgt_lang)],
        )
    prompt_template = Llama2PromptTemplate(system_prompt=system_prompt)

    message = message_template.format(
        src_lang=_lang_code_to_name(src_lang),
        tgt_lang=_lang_code_to_name(tgt_lang),
        src_sent=src_sent,
    )
    prompt_template.add_user_message(message)
    prompt = prompt_template.build_prompt()
    prompt += "Sure, here's the translation:\n"
    return prompt

def get_mt_prompt_makeup(src_sent, src_lang, tgt_lang):
    prompt = get_mt_prompt(src_sent, src_lang, tgt_lang)
    prompt = prompt.replace('[INST] <<SYS>>\n', '<|system|>\n')
    prompt = prompt.replace('<</SYS>>[INST] ', '<|user|>\n')
    prompt = prompt.replace(' [/INST]', '\n<|assistant|>\n')
    return prompt

def get_mt_prompt_tlp_all(src_sent, src_lang, tgt_lang):
    target_prompt = {
        'fr': 'Traduit comme suit:\n',
        'es': 'Traduce como sigue:\n',
        'pt': 'Traduz como segue:\n',
        'vi': 'Dịch như sau:\n',
        'ja': '次のように翻訳します：\n',
        'ar': 'ترجم كما يلي:\n',
        'sv': 'Översätt som följer:\n',
        'ko': '다음과 같이 번역하십시오:\n',
        'de': 'Übersetzen Sie wie folgt:\n',
        'zh': '翻译如下：\n',
    }
    message_template = {
        'fr': "{src_sent}\n\ntraduit en français",
        'es': "{src_sent}\n\ntraducido al español",
        'pt': "{src_sent}\n\ntraduzido para o português",
        'vi': "{src_sent}\n\ndịch sang tiếng Việt",
        'ja': "{src_sent}\n\n日本語に翻訳",
        'ar': "{src_sent}\n\nمترجم إلى العربية",
        'sv': "{src_sent}\n\növersatt till svenska",
        'ko': "{src_sent}\n\n한국어로 번역",
        'de': "{src_sent}\n\nins Deutsche übersetzt",\
        'zh': "{src_sent}\n\n翻译成中文",
    }
    system_prompt = Multilingual_SYSTEM_PROMPT[tgt_lang].format(
        src_lang=_lang_code_to_name(src_lang),
        tgt_lang=_lang_code_to_name(tgt_lang),
    )

    prompt_template = Llama2PromptTemplate(system_prompt=system_prompt)

    # message_template =  "{src_sent}\n\nTranslate to {tgt_lang}"

    message = message_template[tgt_lang].format(
        # src_lang=_lang_code_to_name(src_lang),
        # tgt_lang=_lang_code_to_name(tgt_lang),
        src_sent=src_sent,
    )
    prompt_template.add_user_message(message)
    prompt = prompt_template.build_prompt()
    # prompt += "Sure, here's the translation:\n"
    prompt += target_prompt[tgt_lang]
    return prompt

def get_mt_prompt_tlp(src_sent, src_lang, tgt_lang, one_shot=False, system_prompt=MT_SYSTEM_PROMPT, message_template=TEMPLATE_0):
    target_prompt = {
        'fr': 'Traduit comme suit:\n',
        'es': 'Traduce como sigue:\n',
        'pt': 'Traduz como segue:\n',
        'vi': 'Dịch như sau:\n',
        'ja': '次のように翻訳します：\n',
        'ar': 'ترجم كما يلي:\n',
        'sv': 'Översätt som följer:\n',
        'ko': '다음과 같이 번역하십시오:\n',
        'de': 'Übersetzen Sie wie folgt:\n',
        'zh': '翻译如下：\n',
    }
    system_prompt = system_prompt.format(
        src_lang=_lang_code_to_name(src_lang),
        tgt_lang=_lang_code_to_name(tgt_lang),
    )
    if one_shot:
        system_prompt += "\n\nExample instruction:\n{instruction}\n\nExample response:\n{target_prompt}{response}".format(
            instruction=message_template.format(
                src_lang=_lang_code_to_name(src_lang),
                tgt_lang=_lang_code_to_name(tgt_lang),
                src_sent=one_shot_sentences[FLORES101_CONVERT.get(src_lang, src_lang)],
            ),
            target_prompt=target_prompt[tgt_lang],
            response=one_shot_sentences[FLORES101_CONVERT.get(tgt_lang, tgt_lang)],
        )
    prompt_template = Llama2PromptTemplate(system_prompt=system_prompt)

    message = message_template.format(
        src_lang=_lang_code_to_name(src_lang),
        tgt_lang=_lang_code_to_name(tgt_lang),
        src_sent=src_sent,
    )
    prompt_template.add_user_message(message)
    prompt = prompt_template.build_prompt()
    # prompt += "Sure, here's the translation:\n"
    prompt += target_prompt[tgt_lang]
    return prompt

def get_mt_contrastive_prompt(src_sent, src_lang, tgt_lang, one_shot=False, system_prompt=MT_SYSTEM_PROMPT, message_template=TEMPLATE_0):

    system_prompt = system_prompt.format(
        src_lang=_lang_code_to_name(src_lang),
        tgt_lang=_lang_code_to_name(tgt_lang),
    )
    if one_shot:
        system_prompt += "\n\nExample instruction:\n{instruction}\n\nExample response:\nSure, here's the translation:\n{response}".format(
            instruction=message_template.format(
                src_lang=_lang_code_to_name(src_lang),
                tgt_lang=_lang_code_to_name(src_lang),
                src_sent=one_shot_sentences[FLORES101_CONVERT.get(src_lang, src_lang)],
            ),
            response=one_shot_sentences[FLORES101_CONVERT.get(tgt_lang, tgt_lang)],
        )
    prompt_template = Llama2PromptTemplate(system_prompt=system_prompt)

    message = message_template.format(
        src_lang=_lang_code_to_name(src_lang),
        tgt_lang=_lang_code_to_name(src_lang),
        src_sent=src_sent,
    )
    prompt_template.add_user_message(message)
    prompt = prompt_template.build_prompt()
    prompt += "Sure, here's the translation:\n"
    return prompt    


if __name__ == '__main__':
    print(get_mt_prompt('{input}', src_lang='en', tgt_lang='de', one_shot=False))
    raise RuntimeError("Unexpected input")