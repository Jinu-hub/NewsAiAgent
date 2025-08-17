
import dotenv

dotenv.load_dotenv()

from crewai import Crew, Agent, Task
from crewai.project import CrewBase, agent, task, crew
from tools import count_letters

@CrewBase
class TranslatorCrew:
    """
    특정 목표 달성을 위해 협력하는 AI 에이전트 팀 (Crew)
    
    CrewAI 에이전트는 전문화된 팀 멤버처럼 동작하며, 다음과 같은 능력을 가짐:
    • 특정 작업 수행 (Perform specific tasks)
    • 역할과 목표를 바탕으로 한 의사결정 (Make decisions based on role and goal)
    • 도구를 사용한 목표 달성 (Use tools to accomplish objectives)
    • 다른 에이전트와의 소통 및 협업 (Communicate and collaborate)
    • 상호작용 기억 유지 (Maintain memory of interactions)
    • 작업 위임 능력 (Delegate tasks when allowed)
    """

    @agent
    def translator_agent(self):
        """
        언어 처리를 담당하는 전문 에이전트를 생성
        
        CrewAI 에이전트의 3가지 핵심 요소 (agents.yaml에서 설정):
        
        • Role (역할): 에이전트의 기능과 전문성을 정의하는 핵심 식별자
          - 현재 설정: "Translator to translate from English to Italian"
          - 목적: 크루 내에서 에이전트의 전문 분야와 책임 영역을 명확히 함
        
        • Goal (목표): 에이전트의 의사결정과 행동을 가이드하는 개별 목적
          - 현재 설정: "To be a good and useful translator to avoid misunderstandings"
          - 목적: 작업 수행 시 우선순위와 품질 기준을 제공함
        
        • Backstory (배경 스토리): 에이전트에게 맥락과 개성을 부여하여 자연스러운 상호작용 지원
          - 현재 설정: "You grew up between New York and Palermo..."
          - 목적: 문화적 이해, 언어적 뉘앙스, 전문성의 근거를 제공함
        
        설정 파일에서 에이전트의 역할, 목표, 배경 스토리를 읽어와서 AI Agent 인스턴스를 반환
        
        Returns:
            Agent: 전문화된 역할과 개성을 가진 자율적 AI 에이전트
        """
        return Agent(
            config=self.agents_config["translator_agent"],
        )

    @agent
    def counter_agent(self):
        return Agent(
            config=self.agents_config["counter_agent"],
            tools=[count_letters],
        )

    @task
    def translate_task(self):
        """
        언어 처리의 첫 번째 단계 작업을 정의
        주어진 입력에 대해 명확한 목표와 도구를 사용하여 특정 결과를 생성
        작업은 에이전트에게 할당되어 자율적으로 실행됨
        
        Returns:
            Task: 첫 번째 언어 처리 작업을 수행하는 Task 인스턴스
        """
        return Task(
            config=self.tasks_config["translate_task"],
        )

    @task
    def retranslate_task(self):
        """
        후속 처리 작업을 정의 (순차적 워크플로우의 두 번째 단계)
        첫 번째 작업의 결과를 받아서 추가 처리, 검증, 개선을 수행
        작업 간 의존성과 협업을 통해 더 높은 품질의 최종 결과를 생성
        
        Returns:
            Task: 후속 처리를 수행하는 Task 인스턴스
        """
        return Task(
            config=self.tasks_config["retranslate_task"],
        )

    @task
    def count_task(self):
        return Task(
            config=self.tasks_config["count_task"],
        )

    @crew
    def assemble_crew(self):
        """
        AI 에이전트 팀(Crew)을 조직하고 워크플로우를 관리
        전문화된 에이전트들과 순차적/병렬 작업들을 통합하여 협업 시스템을 구축
        마치 회사의 부서들이 협력하여 비즈니스 목표를 달성하는 것처럼 동작
        
        Returns:
            Crew: 자율적으로 협업하는 AI 에이전트 팀 인스턴스
        """
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            verbose=True,
        )


# AI 에이전트 팀을 초기화하고 협업 작업을 시작 (kickoff)
# 입력 데이터를 제공하여 에이전트들이 자율적으로 목표를 달성하도록 함
TranslatorCrew().assemble_crew().kickoff(
    inputs={
        "sentence": "I'm Nico and I like to ride my bicicle in Napoli",
    }
)