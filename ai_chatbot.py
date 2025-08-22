# ai_chatbot.py
import random

class SeniorAssistantChatbot:
    def __init__(self):
        # Enhanced knowledge base with Telugu support
        self.knowledge_base = {
            "services": {
                "bank": {
                    "description": {
                        "en": "Our volunteers can assist with banking transactions, ATM usage, account balance checks, check deposits, and basic financial matters.",
                        "te": "మా వాలంటీర్లు బ్యాంకింగ్ లావాదేవీలు, ATM ఉపయోగం, ఖాతా బ్యాలెన్స్ తనిఖీలు, చెక్కు డిపాజిట్లు మరియు ప్రాథమిక ఆర్థిక విషయాలలో సహాయం చేయగలరు."
                    },
                    "steps": {
                        "en": "1. Request 'Bank Help' service\n2. Specify your needs (ATM help, deposit, etc.)\n3. Provide your bank details if needed\n4. A volunteer will contact you within 30 minutes",
                        "te": "1. 'బ్యాంక్ సహాయం' సేవను అభ్యర్థించండి\n2. మీ అవసరాలను పేర్కొనండి (ATM సహాయం, డిపాజిట్ మొదలైనవి)\n3. అవసరమైతే మీ బ్యాంక్ వివరాలను అందించండి\n4. ఒక వాలంటీర్ 30 నిమిషాలలో మీతో సంప్రదిస్తారు"
                    },
                    "examples": {
                        "en": [
                            "Can someone help me withdraw money from ATM?",
                            "I need help depositing a check",
                            "How to check my account balance?"
                        ],
                        "te": [
                            "ATM నుండి డబ్బు ఎలా డ్రా చేయాలో ఎవరైనా సహాయం చేయగలరా?",
                            "నాకు చెక్కు డిపాజిట్ చేయడంలో సహాయం కావాలి",
                            "నా ఖాతా బ్యాలెన్స్ ఎలా తనిఖీ చేయాలి?"
                        ]
                    }
                },
                "hospital": {
                    "description": {
                        "en": "We provide companions for hospital visits, medical appointments, medicine pickups, and doctor consultations. Our volunteers can also help with medical form filling.",
                        "te": "మేము ఆసుపత్రి సందర్శనలు, వైద్య నియామకాలు, మందులు తీసుకురావడం మరియు వైద్య సలహాలకు సహచరులను అందిస్తాము. మా వాలంటీర్లు వైద్య ఫారమ్ పూరించడంలో కూడా సహాయపడతారు."
                    },
                    "steps": {
                        "en": "1. Request 'Hospital Visit' service\n2. Provide appointment details (date, time, hospital)\n3. Specify if you need medicine pickup\n4. A volunteer will accompany you",
                        "te": "1. 'హాస్పిటల్ విజిట్' సేవను అభ్యర్థించండి\n2. నియామక వివరాలను అందించండి (తేదీ, సమయం, ఆసుపత్రి)\n3. మీకు మందులు తీసుకురావడం అవసరమైతే పేర్కొనండి\n4. ఒక వాలంటీర్ మీతో వస్తారు"
                    },
                    "examples": {
                        "en": [
                            "I need someone to accompany me to the doctor tomorrow",
                            "Can someone pick up my medicines from Apollo hospital?",
                            "Help with filling medical insurance forms"
                        ],
                        "te": [
                            "రేపు డాక్టర్ దగ్గరకు ఎవరైనా నాతో రావాలి",
                            "అపోలో హాస్పిటల్ నుండి నా మందులు ఎవరైనా తీసుకురాగలరా?",
                            "వైద్య బీమా ఫారమ్లు పూరించడంలో సహాయం"
                        ]
                    }
                },
                "ride": {
                    "description": {
                        "en": "Transportation service to hospitals, banks, markets or any location you need. We provide door-to-door service with assistance for wheelchair users.",
                        "te": "ఆసుపత్రులు, బ్యాంకులు, మార్కెట్లు లేదా మీకు అవసరమైన ఏదైనా ప్రదేశానికి రవాణా సేవ. వీల్చైర్ వినియోగదారులకు సహాయంతో డోర్-టు-డోర్ సేవను మేము అందిస్తాము."
                    },
                    "steps": {
                        "en": "1. Request 'Need a Ride' service\n2. Provide pickup/destination details\n3. Specify if wheelchair assistance needed\n4. A driver will be assigned within 1 hour",
                        "te": "1. 'రైడ్ కావాలి' సేవను అభ్యర్థించండి\n2. పికప్/గమ్యం వివరాలను అందించండి\n3. వీల్చైర్ సహాయం అవసరమైతే పేర్కొనండి\n4. డ్రైవర్ 1 గంటలోపు కేటాయించబడతారు"
                    },
                    "examples": {
                        "en": [
                            "Need ride to Gandhi hospital tomorrow at 10 AM",
                            "Can someone take me to the bank and back?",
                            "Wheelchair transport needed for doctor visit"
                        ],
                        "te": [
                            "రేపు 10 AMకు గాంధీ హాస్పిటల్కు రైడ్ కావాలి",
                            "ఎవరైనా నన్ను బ్యాంకుకు తీసుకువెళ్లి తిరిగి తీసుకురాగలరా?",
                            "డాక్టర్ సందర్శనకు వీల్చైర్ రవాణా అవసరం"
                        ]
                    }
                },
                "grocery": {
                    "description": {
                        "en": "Help with shopping, errands, light household tasks, bill payments, and pharmacy visits. Our volunteers can shop for you or accompany you.",
                        "te": "షాపింగ్, పనులు, తేలికపాటి గృహ పనులు, బిల్లు చెల్లింపులు మరియు ఫార్మసీ సందర్శనలకు సహాయం. మా వాలంటీర్లు మీ కోసం షాపింగ్ చేయవచ్చు లేదా మీతో రావచ్చు."
                    },
                    "steps": {
                        "en": "1. Request 'Grocery Help' service\n2. Provide your shopping list or task details\n3. Specify if you need delivery or company\n4. A volunteer will assist within 24 hours",
                        "te": "1. 'గ్రోసరీ సహాయం' సేవను అభ్యర్థించండి\n2. మీ షాపింగ్ జాబితా లేదా పని వివరాలను అందించండి\n3. మీకు డెలివరీ లేదా కంపెనీ అవసరమైతే పేర్కొనండి\n4. ఒక వాలంటీర్ 24 గంటల్లోపు సహాయం చేస్తారు"
                    },
                    "examples": {
                        "en": [
                            "Need someone to buy vegetables and fruits for me",
                            "Help with paying electricity bill",
                            "Can someone accompany me to the market?"
                        ],
                        "te": [
                            "నా కోసం కూరగాయలు మరియు పండ్లు కొనడానికి ఎవరైనా కావాలి",
                            "విద్యుత్ బిల్లు చెల్లించడంలో సహాయం",
                            "ఎవరైనా నాతో మార్కెట్కు రావచ్చా?"
                        ]
                    }
                },
                "bored": {
                    "description": {
                        "en": "Someone to talk to, read books, play games, or share stories with when you're feeling lonely. We can arrange regular visits or phone calls.",
                        "te": "మీరు ఒంటరిగా ఉన్నప్పుడు మాట్లాడటానికి, పుస్తకాలు చదవడానికి, ఆటలు ఆడడానికి లేదా కథలు పంచుకోవడానికి ఎవరైనా. మేము రెగ్యులర్ సందర్శనలు లేదా ఫోన్ కాల్లను ఏర్పాటు చేయవచ్చు."
                    },
                    "steps": {
                        "en": "1. Request 'Spend Time' service\n2. Let us know your interests (reading, games, etc.)\n3. Specify preferred time and frequency\n4. We'll match you with a companion",
                        "te": "1. 'సమయం గడపండి' సేవను అభ్యర్థించండి\n2. మీ ఆసక్తులను మాకు తెలియజేయండి (పఠనం, ఆటలు మొదలైనవి)\n3. ప్రాధాన్యత సమయం మరియు పౌనఃపున్యాన్ని పేర్కొనండి\n4. మేము మీకు ఒక సహచరుడిని మ్యాచ్ చేస్తాము"
                    },
                    "examples": {
                        "en": [
                            "I'd like someone to talk to in the evenings",
                            "Can someone visit me weekly to play chess?",
                            "Need someone to read the newspaper for me"
                        ],
                        "te": [
                            "సాయంత్రాలు ఎవరితోనైనా మాట్లాడాలనుకుంటున్నాను",
                            "చదరంగం ఆడటానికి ఎవరైనా వారానికి ఒకసారి నన్ను సందర్శించగలరా?",
                            "నా కోసం వార్తాపత్రిక చదవడానికి ఎవరైనా కావాలి"
                        ]
                    }
                }
            },
            "general": {
                "en": [
                    "You can request services through the dashboard or by calling our helpline at 1800-123-4567.",
                    "All our volunteers undergo background checks and training before being assigned.",
                    "Emergency assistance is available 24/7 through the red emergency button on your dashboard.",
                    "You can track your service requests in the 'My Requests' section of your dashboard.",
                    "Our services are completely free for senior citizens aged 60 and above."
                ],
                "te": [
                    "మీరు డాష్బోర్డ్ ద్వారా లేదా మా హెల్ప్‌లైన్ 1800-123-4567 కు కాల్ చేయడం ద్వారా సేవలను అభ్యర్థించవచ్చు.",
                    "కేటాయించబడే ముందు మా వాలంటీర్లందరూ బ్యాక్‌గ్రౌండ్ తనిఖీలు మరియు శిక్షణలోకి వెళతారు.",
                    "మీ డాష్బోర్డ్‌లోని ఎరుపు అత్యవసర బటన్ ద్వారా అత్యవసర సహాయం 24/7 అందుబాటులో ఉంది.",
                    "మీరు మీ డాష్బోర్డ్ యొక్క 'నా అభ్యర్థనలు' విభాగంలో మీ సేవా అభ్యర్థనలను ట్రాక్ చేయవచ్చు.",
                    "60 మరియు అంతకంటే ఎక్కువ వయస్సు గల సీనియర్ సిటిజన్లకు మా సేవలు పూర్తిగా ఉచితం."
                ]
            },
            "greetings": {
                "en": [
                    "Hello! How can I assist you today?",
                    "Welcome to Senior Assistance. How may I help?",
                    "Good day! What service do you need help with?"
                ],
                "te": [
                    "నమస్కారం! ఈరోజు నేను మీకు ఎలా సహాయం చేయగలను?",
                    "సీనియర్ అసిస్టెన్స్‌కు స్వాగతం. నేను మీకు ఎలా సహాయపడగలను?",
                    "మంచి రోజు! మీకు ఏ సేవకు సహాయం కావాలి?"
                ]
            },
            "fallback": {
                "en": [
                    "I'm not sure about that. Would you like me to connect you with a human assistant?",
                    "Let me check that for you. In the meantime, you might find answers in our help section.",
                    "I'm still learning. Could you rephrase your question or ask about our services?"
                ],
                "te": [
                    "దాని గురించి నాకు ఖచ్చితంగా తెలియదు. మీరు మనుష్య సహాయకుడిని కనెక్ట్ చేయాలనుకుంటున్నారా?",
                    "దాని కోసం నేను తనిఖీ చేస్తాను. ఇంతలో, మీరు మా సహాయ విభాగంలో సమాధానాలను కనుగొనవచ్చు.",
                    "నేను ఇంకా నేర్చుకుంటున్నాను. మీరు మీ ప్రశ్నను మళ్లీ రాయవచ్చు లేదా మా సేవల గురించి అడగవచ్చు?"
                ]
            }
        }
        
        # Conversation examples
        self.conversation_examples = {
            "en": [
                {
                    "user": "Can someone help me with bank work?",
                    "bot": "Of course! Our volunteers can assist with banking transactions, ATM usage, account balance checks, and more. Would you like help with something specific?"
                },
                {
                    "user": "I need a ride to the hospital tomorrow",
                    "bot": "We can arrange transportation to the hospital. Please provide the details: 1) Which hospital? 2) What time? 3) Do you need wheelchair assistance?"
                },
                {
                    "user": "I'm feeling lonely",
                    "bot": "I'm sorry to hear that. We can connect you with a friendly companion to talk to or spend time with. Would you prefer in-person visits or phone calls?"
                }
            ],
            "te": [
                {
                    "user": "బ్యాంక్ పనికి ఎవరైనా నాకు సహాయం చేయగలరా?",
                    "bot": "అయితే! మా వాలంటీర్లు బ్యాంకింగ్ లావాదేవీలు, ATM ఉపయోగం, ఖాతా బ్యాలెన్స్ తనిఖీలు మరియు మరిన్నింటికి సహాయం చేయగలరు. మీకు నిర్దిష్టంగా ఏదైనా సహాయం కావాలా?"
                },
                {
                    "user": "రేపు హాస్పిటల్ కు రైడ్ కావాలి",
                    "bot": "మేము ఆసుపత్రికి రవాణా ఏర్పాటు చేయవచ్చు. దయచేసి వివరాలను అందించండి: 1) ఏ ఆసుపత్రి? 2) ఏ సమయం? 3) మీకు వీల్చైర్ సహాయం అవసరమా?"
                },
                {
                    "user": "నేను ఒంటరిగా ఉన్నాను",
                    "bot": "అది విని విచారంగా ఉంది. మేము మిమ్మల్ని మాట్లాడటానికి లేదా సమయం గడపడానికి ఒక స్నేహపూర్వక సహచరుడితో కనెక్ట్ చేయవచ్చు. మీరు వ్యక్తిగతంగా సందర్శనలు లేదా ఫోన్ కాల్‌లను ప్రాధాన్యత ఇస్తారా?"
                }
            ]
        }

    def get_response(self, query, language="en"):
        query_lower = query.lower()
        
        # Check for greetings
        if any(word in query_lower for word in ["hello", "hi", "hey", "greetings", "namaskaram", "namaste"]):
            return random.choice(self.knowledge_base["greetings"][language])
        
        # Check for service inquiries
        for service, info in self.knowledge_base["services"].items():
            if service in query_lower or any(word in query_lower for word in info["examples"][language]):
                response = f"{info['description'][language]}\n\n{info['steps'][language]}"
                if language == "en":
                    response += "\n\nExamples:\n" + "\n".join(info["examples"][language])
                else:
                    response += "\n\nఉదాహరణలు:\n" + "\n".join(info["examples"][language])
                return response
        
        # Check for general questions
        if any(word in query_lower for word in ["how", "what", "where", "when", "can i", "help", "sahayam"]):
            return random.choice(self.knowledge_base["general"][language])
        
        # Fallback response
        return random.choice(self.knowledge_base["fallback"][language])

    def get_conversation_example(self, language="en"):
        return random.choice(self.conversation_examples[language])

# Initialize chatbot instance
chatbot = SeniorAssistantChatbot()